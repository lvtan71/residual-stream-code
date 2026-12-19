"""Loss masking and stale rollouts in a two-turn tool-use task.

The Notebook Assistant sees a question token, picks a search query (turn 1),
the environment returns three observation tokens, and the assistant cites a
note (turn 2). Reward is 1 when the citation is the right note, else 0.

    [question] [query] [obs1 obs2 obs3] [citation]
                 ^ assistant              ^ assistant

The observation is [note id, filler, filler] when the query is right for the
question, and [ERR, filler, filler] otherwise. Fillers are random, as search
snippets are to the policy. A small GRU language model is first fine-tuned on
the format (query, then copy the note id from the observation, or answer NONE
after ERR), with the query chosen at random, so RL has to learn which query
each question needs.

Part A: assistant-only loss mask vs no mask, on-policy.
Part B: rollouts from weights tau steps old, three objectives.
"""

import collections
import statistics

import torch

# Runs on CPU on purpose: a model this small is fastest there, and every
# machine can run it. One thread keeps the numbers repeatable.
torch.set_num_threads(1)

NQ, NS, NF = 24, 8, 8                      # questions, queries, filler tokens
S0 = NQ                                    # questions are tokens 0..NQ-1
D0 = S0 + NS                               # note ids
ERR = D0 + NQ
NONE = ERR + 1                             # the assistant's "no note found"
F0 = NONE + 1
V = F0 + NF
OBS_ONLY = [ERR] + list(range(F0, F0 + NF))   # tokens only the environment emits
QUERY = [3 * q % NS for q in range(NQ)]       # the query that finds note q
A_POS = [1, 5]                                # assistant positions in the sequence
G, QB, MINI, EPS = 8, 8, 4, 0.2               # group, questions per step, minibatches, clip
STEPS, LR = 300, 3e-3
SEEDS = [0, 1, 2, 3, 4]


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(V, 32)
        self.rnn = torch.nn.GRU(32, 64, batch_first=True)
        self.out = torch.nn.Linear(64, V)

    def forward(self, x):                     # logits for the next token
        return self.out(self.rnn(self.emb(x))[0])


def observe(q, s, gen):
    hit = s == torch.tensor(QUERY)[q]
    first = torch.where(hit, D0 + q, torch.full_like(q, ERR))
    fill = F0 + torch.randint(0, NF, (len(q), 2), generator=gen)
    return torch.cat([first[:, None], fill], 1)


def token_logp(model, seq):
    lp = model(seq[:, :-1]).log_softmax(-1)
    return lp.gather(-1, seq[:, 1:, None])[..., 0]        # (B, 5): positions 1..5


def sft(model, gen):
    # format fine-tuning: a random query, then copy the note id, or say NONE
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(300):
        q = torch.randint(0, NQ, (64,), generator=gen)
        s = S0 + torch.randint(0, NS, (64,), generator=gen)
        obs = observe(q, s - S0, gen)
        c = torch.where(obs[:, 0] == ERR, torch.full_like(q, NONE), obs[:, 0])
        seq = torch.cat([q[:, None], s[:, None], obs, c[:, None]], 1)
        lp = token_logp(model, seq)
        loss = -lp[:, [0, 4]].mean()          # assistant tokens only
        opt.zero_grad(); loss.backward(); opt.step()


def train(seed, mask=True, tau=0, method="clip"):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Policy()
    sft(model, gen)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    behav = Policy()
    history = collections.deque([{k: v.clone() for k, v in model.state_dict().items()}],
                                maxlen=tau + 1)
    loss_mask = torch.zeros(5)
    loss_mask[[0, 4]] = 1.0                   # targets at positions 1 and 5
    if not mask:
        loss_mask[:] = 1.0                    # also trains on tool tokens
    clip_frac, ess_list = [], []
    for step in range(STEPS):
        behav.load_state_dict(history[0])     # weights from tau steps ago
        q = torch.randint(0, NQ, (QB,), generator=gen).repeat_interleave(G)
        seq, reward = rollout(behav, q, gen)
        lp_behav = token_logp(behav, seq).detach()
        with torch.no_grad():
            lp_prox = token_logp(model, seq)  # current weights before this update
        r = reward.view(QB, G)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, unbiased=False, keepdim=True) + 1e-4)).view(-1)
        w = (lp_prox - lp_behav)[:, [0, 4]].exp().flatten()
        ess_list.append((w.sum() ** 2 / (len(w) * (w ** 2).sum())).item())
        for idx in torch.randperm(len(q), generator=gen).chunk(MINI):
            lp = token_logp(model, seq[idx])
            A = adv[idx, None]
            if method == "decoupled":         # AReaL eq. 5: trust region at pi_prox
                ratio = (lp - lp_prox[idx]).exp()
                weight = (lp_prox[idx] - lp_behav[idx]).exp()
                obj = weight * torch.min(ratio * A, ratio.clamp(1 - EPS, 1 + EPS) * A)
            else:                             # ratio against the behavior policy
                ratio = (lp - lp_behav[idx]).exp()
                if method == "naive":
                    obj = ratio * A
                else:
                    obj = torch.min(ratio * A, ratio.clamp(1 - EPS, 1 + EPS) * A)
            m = loss_mask.expand_as(lp)
            loss = -(obj * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            out = ((ratio - 1).abs() > EPS).float()[:, [0, 4]]
            clip_frac.append(out.mean().item())
        history.append({k: v.clone() for k, v in model.state_dict().items()})
    return evaluate(model, gen), statistics.mean(clip_frac), statistics.mean(ess_list)


def rollout(model, q, gen):
    # the policy samples token ids; map a query token back to its index
    with torch.no_grad():
        s = torch.multinomial(model(q[:, None])[:, -1].softmax(-1), 1, generator=gen)[:, 0]
        obs = observe(q, s - S0, gen)
        prefix = torch.cat([q[:, None], s[:, None], obs], 1)
        c = torch.multinomial(model(prefix)[:, -1].softmax(-1), 1, generator=gen)[:, 0]
    return torch.cat([prefix, c[:, None]], 1), (c == D0 + q).float()


@torch.no_grad()
def evaluate(model, gen):
    q = torch.arange(NQ).repeat_interleave(32)
    seq, reward = rollout(model, q, gen)
    hit = (seq[:, 1] - S0 == torch.tensor(QUERY)[q]).float()   # right query chosen
    probs = model(seq[:, :-1]).softmax(-1)
    # probability the policy puts on tool-only tokens where it has to act
    leak = probs[:, [p - 1 for p in A_POS]][..., OBS_ONLY].sum(-1).mean()
    obs_lp = token_logp(model, seq)[:, 1:4].mean()   # log-likelihood of tool output
    return reward.mean().item(), hit.mean().item(), leak.item(), obs_lp.item()


def main():
    print(f"{NQ} questions, {NS} queries, groups of {G}, {QB} questions per step, "
          f"{MINI} minibatches, eps {EPS}, {STEPS} steps, Adam lr {LR}, seeds {SEEDS}")
    print("eval: 32 sampled episodes per question after training, mean (std) over seeds")
    base = []
    for s in SEEDS:                           # the starting point of every run
        torch.manual_seed(s)
        gen = torch.Generator().manual_seed(s)
        model = Policy()
        sft(model, gen)
        base.append(evaluate(model, gen))
    rew, hit = [b[0] for b in base], [b[1] for b in base]
    print(f"after format fine-tuning only: reward {statistics.mean(rew):.3f} "
          f"({statistics.stdev(rew):.3f}), right query {statistics.mean(hit):.3f}")
    print()
    print("Part A: on-policy (tau = 0), clipped GRPO")
    print(f"{'loss mask':<16}{'reward':>16}{'right query':>17}{'tool-token mass':>17}"
          f"{'tool-token log p':>20}")
    for mask, label in ((True, "assistant only"), (False, "none")):
        rew, hit, leak, obs = zip(*[train(s, mask=mask)[0] for s in SEEDS])
        print(f"{label:<16}"
              f"{statistics.mean(rew):>9.3f} ({statistics.stdev(rew):.3f})"
              f"{statistics.mean(hit):>10.3f} ({statistics.stdev(hit):.3f})"
              f"{statistics.mean(leak):>17.1e}"
              f"{statistics.mean(obs):>12.2f} ({statistics.stdev(obs):.2f})")
    print()
    print("Part B: rollouts from weights tau steps old, assistant-only mask")
    print(f"{'tau':>4} {'objective':<11}{'reward':>15}{'clip frac':>11}{'ESS/N':>8}")
    for tau in (0, 1, 2, 4, 8):
        for method in ("naive", "clip", "decoupled"):
            res = [train(s, tau=tau, method=method) for s in SEEDS]
            rew = [r[0][0] for r in res]
            print(f"{tau:>4} {method:<11}{statistics.mean(rew):>9.3f} ({statistics.stdev(rew):.3f})"
                  f"{statistics.mean(r[1] for r in res):>11.3f}"
                  f"{statistics.mean(r[2] for r in res):>8.3f}")


if __name__ == "__main__":
    main()
