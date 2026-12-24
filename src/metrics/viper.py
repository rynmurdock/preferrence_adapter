'''
python src/metrics/viper.py
'''

import torch
import os
from PIL import Image
from tqdm import tqdm

from peft import PeftModel
from transformers import AutoProcessor, AutoModelForImageTextToText

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from model import get_model_and_tokenizer
from data import get_dataloader
from config import main_config as config

def initialize_processor_and_model():
    processor = AutoProcessor.from_pretrained(
        "HuggingFaceM4/idefics2-8b",
        size={"longest_edge": 448, "shortest_edge": 378},
        do_image_splitting=False
    )

    # embed_tokens can be offloaded to cpu then is mishandled by auto device map, so we choose strange #s
    model = AutoModelForImageTextToText.from_pretrained("HuggingFaceM4/idefics2-8b",
                                                        torch_dtype=torch.bfloat16, 
                                                        device_map='auto',
                                                        max_memory={0: "10GiB", })
    model = PeftModel.from_pretrained(
        model, "EPFL-VILAB/Metric-ViPer", device_map='auto', max_memory={0: "10GiB", }
    )

    return processor, model


def calculate_score(processor, model, context_images, query_image, ):
    prompt = ""
    inner_c_imgs = context_images[:]

    for _ in range(len(context_images) // 2):
        prompt = prompt + "User:<image>Score for this image?<end_of_utterance>\n"
        prompt = prompt + "Assistant: -<end_of_utterance>\n"
        prompt = prompt + "User:<image>Score for this image?<end_of_utterance>\n"
        prompt = prompt + "Assistant: +<end_of_utterance>\n"

    inner_c_imgs.append(Image.open(query_image).resize((448, 448))
                        )

    prompt = prompt + "User:<image>Score for this image?<end_of_utterance>\n"
    prompt = prompt + "Assistant: "

    inputs = processor(text=prompt, images=inner_c_imgs, return_tensors="pt")
    # device is auto
    inputs = {k: v.to("cuda:0") for k, v in inputs.items()}

    with torch.no_grad():
            outputs = model(**inputs)

    logits = outputs.get("logits")
    score = torch.exp(logits[:, -1][:, 648]) / (torch.exp(logits[:, -1][:, 648]) + torch.exp(logits[:, -1][:, 387]))
    score = score.item()
    return score

def load_context_images(negative_images, positive_images):
    context_images = []
    for i in range(len(negative_images)):
        context_images.append(Image.open(negative_images[i]).resize((448, 448)))
        context_images.append(Image.open(positive_images[i]).resize((448, 448)))

    return context_images


def generate_images(n_images_to_eval):
    os.makedirs(config.log_dir, exist_ok=True, )
    config.do_compile = False
    model = get_model_and_tokenizer(config.transformer_model_path, config.device, config.dtype, config.seed, False, config)

    _, val_dataloader = get_dataloader(config.data_path, config.val_data_path, batch_size=1, 
                                       num_workers=1, k=config.k, demographic_vocab=None,)

    val_dataloader_iter = iter(val_dataloader)
    evaled_images_ind = 0
    # NOTE: we shuffle over data & seeds but only grab ~5 users
    #   from PAMELA
    while evaled_images_ind < n_images_to_eval:
        try:
            v_batch = next(val_dataloader_iter)
        except:
            val_dataloader_iter = iter(val_dataloader)
            v_batch = next(val_dataloader_iter)
            
        negative_images, positive_images, positive_scores, negative_scores = [], [], [], []
        high_im = None
        high_sc = None
        for score, img, prompt in zip(v_batch['sample_scores'][0], v_batch['sample_pixels'][0], v_batch['sample_prompts'][0]):
            if score <= 2:
                negative_images.append(img)
                negative_scores.append(int(score))
            elif score >= 4:
                # grab a liked image if available & needed
                #   we don't use 'target_pixels' / 'input_prompts' keys 
                #   because targets often are not high-scores 
                #   (though we prioritize them here) in training.
                if not high_im:
                    high_im = img
                    high_sc = score
                    high_prompt = prompt
                else:
                    positive_images.append(img)
                    positive_scores.append(int(score))

        if len(positive_images) >= 8 and len(negative_images) >= 8 and high_im:
            os.makedirs(f'{config.log_dir}/{evaled_images_ind}/', exist_ok=True, )

            for n, p, ind in zip(negative_images, positive_images, range(8)):
                p.save(f'{config.log_dir}/{evaled_images_ind}/pos_{ind}.png')
                n.save(f'{config.log_dir}/{evaled_images_ind}/neg_{ind}.png')

            negative_images = negative_images[:config.k]
            positive_images = positive_images[:config.k]
            negative_scores = negative_scores[:config.k]
            positive_scores = positive_scores[:config.k]

            pred_query_image = model.do_qual_val(negative_images+positive_images, 
                                                sample_scores=negative_scores+positive_scores,
                                                target_scores=[high_sc],
                                                text_prompt=high_prompt,
                                                seeds=[evaled_images_ind])[0]
            pred_query_image.save(f'{config.log_dir}/{evaled_images_ind}/pred.png')

            # NOTE we could do a version where we match on <score at 3 should be middling match>
            #   but instead look for a score at 5 -> match of 1
            gt_query_image = high_im
            gt_query_image.save(f'{config.log_dir}/{evaled_images_ind}/target.png')
            # gt_query_image = v_batch['target_pixels'][0]
            evaled_images_ind += 1

    del model

def score_images(n_images_to_eval):
    # TODO verify we can use AutoModelForImageTextToText in place of
    #   deprecated AutoModelForImage2Seq
    processor, model = initialize_processor_and_model()

    score_differences = []
    for ind in tqdm(range(n_images_to_eval)):
        negative_images = [f'{config.log_dir}/{ind}/neg_{j}.png' for j in range(8)]
        positive_images = [f'{config.log_dir}/{ind}/pos_{j}.png' for j in range(8)]
        pred_query_image = f'{config.log_dir}/{ind}/pred.png'
        gt_query_image = f'{config.log_dir}/{ind}/target.png'

        context_images = load_context_images(negative_images, positive_images)
        score = calculate_score(processor, model, context_images, pred_query_image, )
        gt_score = calculate_score(processor, model, context_images, gt_query_image, )

        print(score, gt_score, f'{config.log_dir}/{ind}/')
        score_differences.append(abs(score - gt_score))
    print(score_differences)
    print("Avg difference in score:", sum(score_differences)/len(score_differences))     


def main(n_images_to_eval=32):
    config.log_dir = './logs/eval_scratch/'

    generate_images(n_images_to_eval)
    torch.cuda.empty_cache()

    score_images(n_images_to_eval)

if __name__ == "__main__":
    main()

# add-at-end-of-padding-with-text-many-meaning_Onley_Ixionian 50000_ckpt
# [-0.0546875, 0.125, 0.28125, -0.26953125, -0.015625, -0.00390625, -0.02734375, 0.03515625, -0.0859375, -0.01953125, -0.1484375, 0.080078125, 0.015625, -0.10546875, -0.005126953125, -0.30859375, -0.2421875, -0.04296875, -0.01953125, -0.84375, 0.0078125, -0.01953125, -0.298828125, 0.0234375, -0.05078125, -0.0703125, 0.11669921875, 0.01171875, 0.1484375, -0.1630859375, -0.0703125, -0.501953125]
# (abs applied after-the-fact)
# Avg abs difference in score: 0.13164520263671875

# vanilla, sans lora/adapter:
# [0.392578125, 0.09423828125, 0.26171875, 0.0859375, 0.0703125, 0.060546875, 0.0625, 0.00390625, 0.01171875, 0.43359375, 0.046875, 0.0703125, 0.234375, 0.11328125, 0.14453125, 0.171875, 0.2421875, 0.078125, 0.04296875, 0.154296875, 0.18212890625, 0.140625, 0.04296875, 0.34375, 0.40234375, 0.298828125, 0.01171875, 0.125, 0.03515625, 0.03515625, 0.01171875, 0.23828125]
# Avg difference in score: 0.145111083984375




