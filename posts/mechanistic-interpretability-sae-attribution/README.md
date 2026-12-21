# Recover a direction, trace a write, test a prediction

Run from this directory with Python 3.12.13 in a fresh environment. The scripts are independent. To reproduce the captures in article order, run

```sh
python -m pip install torch==2.16.0 transformers==4.57.3 huggingface-hub==0.36.2 numpy==2.5.5 safetensors==0.8.0 tokenizers==0.22.2
python superposition_sae_demo.py > superposition_sae_demo.out
python transcoder_attribution_demo.py > transcoder_attribution_demo.out
python real_lm_sae_eval.py > real_lm_sae_eval.out
```

Apple M4 CPU wall times were 6.996 s, 1.273 s and 11.347 s respectively with the GPT-2 snapshot cached. The first online run downloads public weights and tokenizer files into the Hugging Face cache. Set HF_HUB_OFFLINE=1 for a cached run. Seeds and thread counts are in each file. Ties in topk and floating point kernels can vary across platforms.

- The first run fixes one learned packing and varies the SAE seed. Recovery uses signed cosine. Loads count absolute components of retained unit directions.
- The second trains two channel-restricted MLPs on fixed causal routes. Only the query position is scored. TC metrics use free replacements, attribution uses clean inputs and exact error add-backs. The assertions check the selected path and full direct margin. The random control samples among nearby scalar magnitudes.
- The last uses synthetic sentence prefixes and calibrates L1 sparsity on unlabeled evaluation inputs. Both dictionaries use the same initialization. The steering direction is selected on training examples. KL uses natural logs and excludes the target token before renormalization.
