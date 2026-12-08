#########################################################################################
# Name: pathvqa
# Description: Shared PathVQA loading so every notebook reads the same rows
#   the same way.
#########################################################################################

import os
import io
import glob
import hashlib
import json

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


YES_NO = {"yes", "no"}


def load_split(data_dir, split, with_images=False):
    """ Loads a split 'train', 'validation' or 'test' from the parquet
     parts in the given data_dir. Returns a DataFrame with question,
     answer, is_yes_no, and image_id. Keeps the image bytes with with_images
     is True.
    """
    files = sorted(glob.glob(os.path.join(data_dir, f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"No; {split}; parquet files in; {data_dir}")
    df = pd.concat((pd.read_parquet(fn) for fn in files), ignore_index=True)
    df["answer"] = df["answer"].map(clean_answer)
    df["is_yes_no"] = df["answer"].isin(YES_NO)
    df["image_id"] = df["image"].map(lambda img: hashlib.md5(img["bytes"]).hexdigest())
    if not with_images:
        df = df.drop(columns="image")
    return df


def clean_answer(answer):
    """ Returns one asnswe normalization used everywhere, where strip and lowercase
    are the result.
    """
    return answer.strip().lower()


def load_answer_vocab(fpath):
    """ Loads shared answer vocabulary saved by question_encode notebook.
     Returns (answer_to_idx, unknown_idx) for PathVQADataset
    """
    with open(fpath) as fn:
        vocab = json.load(fn)
    ans_dict = {ans:val for val, ans in enumerate(vocab["answers"])}

    return ans_dict, vocab["unknown_idx"]

#########################################################################################
# Shared Class for loading the PathVQA dataset
#########################################################################################

class PathVQADataset(Dataset):
    """ Basic base PathVQA dataset. Each component plugs its own parts as
     required based on the data format each model requires.
     image_transfrom turns a PIL image into a tensor,
     answer_to_idx maps answer text to a class index, and raw_image to a
     class index.
     return_raw_image returns the original PIL image (explainability overlays)
    """
    def __init__(self, data_dir, split, image_transform=None,
                 answer_to_idx=None, unknown_idx=None, return_raw_image=False):
        self.df = load_split(data_dir, split, with_images=True)
        self.image_transform = image_transform
        self.answer_to_idx = answer_to_idx
        self.unknown_idx = unknown_idx
        self.return_raw_image = return_raw_image

    def __len__(self):
        """ Returns the dataframe length.
        """
        return len(self.df)

    def __getitem__(self, idx):
        """ Returns the structured dataset object. Answers not in the vocabulary
         map to unknown_idx, text stays raw (no tokenization) and no image
         transform at the base level.
        """
        row = self.df.iloc[idx]
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        # dict of items
        sample = {
            "question": row["question"],
            "answer": row["answer"],
            "is_yes_no": bool(row["is_yes_no"]),
            "image_id": row["image_id"],
            "idx": idx,
            "image": self.image_transform(image) if self.image_transform else image,
        }
        if self.answer_to_idx is not None:
            sample["answer_idx"] = self.answer_to_idx.get(row["answer"], self.unknown_idx)
        if self.return_raw_image:
            sample["raw_image"] = image
        return sample
