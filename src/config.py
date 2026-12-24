import logging
logging.basicConfig(level=logging.INFO)
import os
import json
import torch

from dataclasses import dataclass, field, asdict, fields
from copy import deepcopy


@dataclass
class Config:
    ### Model
    transformer_model_path = 'black-forest-labs/FLUX.2-klein-base-4B'
    # load_path = '/home/gabriel/rynmurdock/preferrence_adapter/logs/add-at-end-of-padding-with-text-many-meaning_Onley_Ixionian/50000_ckpt/'
    load_path = None
    
    seed: int = 14
    # number of conditioning sample images with scores
    k: int = 32

    sigma_mu: float = None
    fp32_training: bool = True
    lora_rank: int = None

    sample_teacher: bool = False
    just_inf_timesteps: bool = False
    # just_inf_timesteps will automatically already shift, 
    #   so this does nothing if just_inf_timesteps=False
    shift_timesteps_resolution: bool = True
    # TODO uniform vs logit normal here

    quantize_adam: bool = False
    quantize_model: bool = False

    ### Hparams
    batch_size: int = 2

    # TODO add lr scheduler params here (right now: lower to .1 in 100 steps)
    lr: float = 7e-5

    # TODO add conditioning dropout rate
    #   and val guidance scale
    n_inference_steps: int = 40

    # either use the cached prompt or the prompts from the data
    use_cached_prompt: bool = False
    # mainly acts as attention sink, keeping in-domain
    use_prompt: str = 'The scene.'
    # teacher gives the input image back in most cases
    #   sans instruction
    teacher_use_prompt: str = ''

    ### Training
    epochs: int = 3000000000000
    max_steps: int = 50_000
    val_steps: int = 64

    # this may break with LoRA teacher switching on/off
    # NOTE: running sans compile after reloading a ckpt may lead to an OOM
    do_compile: bool = True
    device: str = 'cuda:0'

    # specifically for *mixed precision*
    # we parse torch dtypes to str on saving & then back on loading for simplicity

    # TODO mixing fp32 & bfloat16 here...
    dtype: torch.dtype = field(default=torch.bfloat16, repr=False)
    activation_checkpointing: bool = True

    ### Data
    data_path: str = '../PAMELA_D/PAMELA/annotations/pamela_train.json'
    val_data_path: str = '../PAMELA_D/PAMELA/annotations/pamela_val_unseen.json'
    num_workers: int = 20
    # width & height side lengths
    resolution: tuple[int, int] = (256, 256)

    ### Logging
    exp_name: str = None
    # TODO max_ckpts to auto-clean checkpoints for longer runs
    save_path: str = './'
    freq: int = 500 # how often we save/log/etc.

    # persona validation (src/metrics/persona_suite.py) at every validation; an empty list turns it off
    val_personas: list = field(default_factory=lambda: ['c06_food', 'c09_cinematic', 'c03_abstract'])
    val_seeds: list = field(default_factory=lambda: [0, 1, 2])
    val_tests: list = field(default_factory=lambda: ['T1', 'T2'])




    def to_json(self, filename):
        # we don't want to mutate our actual class
        cfg = deepcopy(self)

        # e.g. torch.bfloat16 -> bfloat16
        cfg.dtype = str(cfg.dtype).split('.')[-1]
        with open(filename, "w") as f:
            json.dump(asdict(cfg), f)

    @classmethod
    def from_json(cls, filename):
        '''
            An unnecessary class method added solely to horrify non-CS juniors. "o.o.p."s
            Loads a config json file using the config class to make a config object.
        '''

        with open(filename, "r") as file:
            data = json.load(file)

            # Filter kwargs to only include valid parameters
            valid_keys = [field.name for field in fields(cls)]
            valid_kwargs = {k: v for k, v in data.items() if k in valid_keys}
            nonviable_kwargs = {k: v for k, v in data.items() if not k in valid_keys}
            if len(nonviable_kwargs) > 0: logging.warning(
                f"{nonviable_kwargs} are not used in our config, so we're dropping them!")
            config = cls(**valid_kwargs)
        config = parse_dtype(config)
        return config

def parse_dtype(config):
    if not isinstance(config.dtype, torch.dtype):
        if isinstance(config.dtype, str):
            try:
                logging.info(f'{config.dtype=}')
                torch_dtype = getattr(torch, config.dtype)
                config.dtype = torch_dtype
            except Exception as e:
                logging.error(f'Error trying to parse dtype: {e}')
                raise(Exception)
        else:
            assert False, f'{config.dtype} is not a torch dtype'
    return config


def verify_config_validity(config):
    parse_dtype(config)

    if config.do_compile:
        logging.warning('Compilation may require many minutes of wait ' \
        'up front and show warnings/errors before starting.')
    assert not (config.quantize_model and config.lora_rank), (
            'Saving LoRAs on quantized models is broken, so would need to patch the fn.')

main_config = Config()



if __name__ == "__main__":
    # TODO use pytest insteadf
    orig_main_config = Config()
    orig_main_config.to_json('./placeholder_conf.json')
    new_conf = Config.from_json('./placeholder_conf.json')
    assert orig_main_config == new_conf, (
        'Original and reloaded configs are not equal!'
        f'\n{new_conf=}'
        f'\nOriginal: {orig_main_config=}')
    os.remove('./placeholder_conf.json')


