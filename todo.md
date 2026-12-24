

##### Next up:

[] deterministic dataloaders
[] variable-history training; how to drop in such a way that we cover the different history lengths U(4, 32)
[] lora before/during for PAMELA mean aesthetics
[x] discretize good/bad over [1, 5] -> dislike, no strong feelings, like
[x] text conditioning on
  [x] leave text off for personas (this leads to ofc bad uncond results when training for cond)
  [x] update viper
  [] run viper in val.
[] low-score CFG: same history or no history but with low (1) score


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

[] setup eval prompt sensically (`green dog` is suboptimal here)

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


##### Done

[x] many others since deleted :)

[x] multiple seeds for val
[x] cache negative prompt 
  [x] & use any place where .zeros_like() would be on text prompts in training
[x] `self.adapt_in_linear = torch.nn.Linear(7680, 256)` is quite bad; fix with padding

