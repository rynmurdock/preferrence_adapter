'''Persona validation suite, shared by scripts/validate.py (full) and src/train.py (light, at each validation).'''
import random
from itertools import permutations
import numpy as np
import torch
from PIL import Image
from personas import load_personas, image_groups, select_personas
from metrics.persona_judge import PersonaJudge


def histories(personas, k, data_root='PAMELA'):
    '''{(test, persona): (image paths, scores)}, from held-out images only.
    T1: the persona's own k images, all rated 5. T2: one mixed history, 5 for the persona's own, 1 for the rest.
    T3: T1's images, all rated 1.'''
    train = set(image_groups(data_root, ['train']))
    own = {n: random.Random(0).sample(sorted(p for p in m if p not in train), k)
           for n, m in load_personas(personas).items()}
    mixed = [own[n][i] for i in range(k) for n in personas][:k]
    H = {}
    for n in personas:
        H['T1', n] = own[n], [4] * k
        H['T2', n] = mixed, [4 if p in own[n] else 2 for p in mixed]
        H['T3', n] = own[n], [2] * k
    return H


def generate(model, H, seeds, data_root, guidance=9, steps=50, ):
    '''{(test, persona, seed): image}, with the repo's sampler, asking for a 5'''
    images = {}
    with torch.no_grad():
        for (test, n), (paths, scores) in H.items():
            history = [Image.open(f'{data_root}/{p}').convert('RGB') for p in paths]
            for s in seeds:
                img = model.do_qual_val(history, guidance, sample_scores=scores, target_scores=[5],
                                                       seeds=[s], n_inference_steps=steps)[0]
                images[test, n, s] = img
    return images


def make_judge(personas, device, data_path):
    '''Judge among all the large personas, so an image that looks like something else counts as a miss'''
    return PersonaJudge(sorted(set(select_personas(data_path=data_path)) | set(personas)), device, root=data_path)


def hits_and_p(verdict, personas, seeds, test):
    '''(hits, total, exact p): how often shuffling the personas within each seed does at least as well'''
    hits = sum(verdict[test, n, s] == n for n in personas for s in seeds)
    null = np.array([1.0])
    for s in seeds:
        counts = np.bincount([sum(verdict[test, n, s] == m for n, m in zip(personas, perm))
                              for perm in permutations(personas)], minlength=len(personas) + 1)
        null = np.convolve(null, counts / counts.sum())
    return hits, len(personas) * len(seeds), null[hits:].sum()
