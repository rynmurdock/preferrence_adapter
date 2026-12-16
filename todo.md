

##### Next up:
[] cache negative prompt (any place where .zeros_like() would be on text prompts must be replaced)
[] train only the adapter model, none of the DiT
[] smaller adapter for even smaller-scale experiments

[x] integrate preference prior + gaze-conditioned diffusion's relevant code
  [x] update training +
  [x] adapter architecture
[x] append adapter-processed semantic embeds to set pre-cached prompts (better initialization)

##### Experiments:
[] lora, lr, etc.
[] ablating a user ID conditioning with preferrence history conditioning
  - if performance is comparable, we've "solved" the cold start problem

##### Features:
[] re-enable demographics conditioning
[] integrate Gabriel's rebeca quant eval

[] condition on 
  [x] scores + image embeds
    - can likely improve design here
  [] text prompt
  [] demographics

[] val should show inputted images + their scores

[] clean up ckpts as they save so max of K ckpts are kept

[] qual eval
  [] pad & drop so that we could give just e.g. 2 images instead of four
  [] and run with negative prompt score=1 -> cond score=5 (instead of uncond is fully uncond)

[] D-OPSD
  - for now we just use the base model.


auto-start tensorboard with launch script

##### Codebase improvements
[] stash current .py files into logs each training run
[] avoid storing e.g. both model.config.seed and model.seed

