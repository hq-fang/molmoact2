import logging
from os.path import join

import datasets

from olmo.data.dataset import Dataset, DATA_HOME, Ai2HfDataset, HfDataset
from olmo.data.utils import maybe_download_and_unzip

log = logging.getLogger(__name__)


COCO2014_URLS_IMAGES = {
    "val2014": "http://images.cocodataset.org/zips/val2014.zip",
    "train2014": "http://images.cocodataset.org/zips/train2014.zip",
    "test2015": "http://images.cocodataset.org/zips/test2015.zip",
}

COCO2017_URLS_IMAGES = {
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",
    "test2017": "http://images.cocodataset.org/zips/test2017.zip",
}

VG_URLS = {
    "VG_100K_2": "https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip",
    "VG_100K": "https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip",
}


def _ensure_vg_downloaded():
    for name, url in VG_URLS.items():
        maybe_download_and_unzip(join(DATA_HOME, "images", "vg"), url, name)


def _ensure_coco2014_downloaded():
    for name, url in COCO2014_URLS_IMAGES.items():
        maybe_download_and_unzip(join(DATA_HOME, "images", "coco"), url, name)


def _ensure_coco2017_downloaded():
    for name, url in COCO2017_URLS_IMAGES.items():
        maybe_download_and_unzip(join(DATA_HOME, "images", "coco"), url, name)


class TextVqa(Ai2HfDataset):
    IMAGE_HOME = join(DATA_HOME, "text_vqa")
    HF_SOURCE = "allenai/molmo2-text-vqa"
    IMAGE_URLS = {
        "train_images": "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip",
        "test_images": "https://dl.fbaipublicfiles.com/textvqa/images/test_images.zip",
    }

    @classmethod
    def download(cls, n_procs=1):
        for name, url in cls.IMAGE_URLS.items():
            maybe_download_and_unzip(join(cls.IMAGE_HOME, name), url)
        for k in ["train", "validation", "test"]:
            datasets.load_dataset_builder(cls.HF_SOURCE, name=k).download_and_prepare()

    def __init__(self, split: str):
        super().__init__(split, self.HF_SOURCE, "text_vqa")


class Vqa2(Ai2HfDataset):
    HF_SOURCE = "allenai/molmo2-vqa2-2014"

    @classmethod
    def download(cls, n_procs=1):
        _ensure_coco2014_downloaded()
        for k in ["train", "validation", "test"]:
            datasets.load_dataset_builder(cls.HF_SOURCE, name=k).download_and_prepare()

    def __init__(self, split: str, flatten_annotations=False, sample=None):
        super().__init__(split, self.HF_SOURCE, "vqa2", sample=sample,
                         flatten_annotations=flatten_annotations)


class TallyQa(Ai2HfDataset):
    HF_SOURCE = "allenai/molmo2-tally-qa"

    @classmethod
    def download(cls, n_procs=1):
        _ensure_coco2014_downloaded()
        _ensure_vg_downloaded()
        for k in ["train", "test"]:
            datasets.load_dataset_builder(cls.HF_SOURCE, name=k).download_and_prepare()

    def __init__(self, split: str, flatten_annotations=False, sample=None):
        super().__init__(split, self.HF_SOURCE, "tally_qa", sample=sample,
                         flatten_annotations=flatten_annotations)


class AOkVqa(Dataset):
    HF_SOURCE = "allenai/molmo2-a-ok-vqa"
    SPLITS = ["train", "val", "test"]

    @classmethod
    def download(cls, n_procs=1):
        _ensure_coco2017_downloaded()
        for k in ["train", "val", "test"]:
            datasets.load_dataset_builder(cls.HF_SOURCE, name=k).download_and_prepare()

    def __init__(self, split: str, direct_answer, flatten=False):
        self.data = datasets.load_dataset(self.HF_SOURCE, name=split, keep_in_memory=flatten)["train"]
        self.direct_answer = direct_answer
        if flatten:
            self.data = flatten_list([dict(message_list=[msg]) for msg in ex["message_list"]]
                                     for ex in self.data)
        self.split = split
        if self.split in ["validation", "test"] and direct_answer:
            assert flatten
            self.data = [x for x in self.data if not x["difficult_direct_answer"]]

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        example = dict(self.data[item])
        metadata = {}
        for k in list(example):
            if k.startswith("metadata/"):
                metadata[k[len("metadata/"):]] = example.pop(k)
        if len(example["message_list"]) == 1:
            metadata["example_id"] = example["message_list"][0]["question_id"]
        example["metadata"] = metadata
        example["image"] = join(DATA_HOME, example["image"])

        messages = []
        for msg in example["message_list"]:
            if self.direct_answer:
                msg = dict(
                    question=msg["question"],
                    answers=msg["direct_answers"],
                    style="a_okvqa_da"
                )
            else:
                msg = dict(
                    question=msg["question"],
                    options=msg["choices"],
                    answer_idx=msg.get("answer_idx"),
                    style="a_okvqa_mc"
                )
            messages.append(msg)
        example["message_list"] = messages
        return example


class ChartQa(HfDataset):
    """
    ChartQA dataset from HuggingFace M4 project. Can be weighted to balanced human/synthetic data
    """
    PATH = "HuggingFaceM4/ChartQA"

    def __init__(self, split: str, parts="both", weighted=False, keep_in_memory=False):
        assert split in ["train", "validation", "test"]
        assert parts in ["human", "augmented", "both"]

        if split == "validation":
            split = "val"
        self.updated_split = split
        self.weighted = weighted
        self.parts = parts
        super().__init__(split, keep_in_memory=keep_in_memory)
        if self.parts != "both":
            # Filter out either human or aug datasets
            to_keep = 0 if (self.parts == "human") else 1
            self.dataset = self.dataset.filter(
                lambda x: x == to_keep,
                input_columns=["human_or_machine"]
            )

    def get(self, item, rng):
        ex = self.dataset[item]
        ex = dict(
            image=ex["image"],
            question=ex["query"],
            answers=ex["label"],
            style="chart_qa",
            metadata=dict(
                is_human=ex['human_or_machine'] == 0,
            )
        )
        if self.weighted:
            is_human = ex["metadata"]["is_human"]
            # Weight to balanced human/augmented sets
            if is_human:
                w = 2*20901/(20901+7398)
            else:
                w = 2*7398/(20901+7398)
            ex["weight"] = w
        return ex


class PixmoMulitDocQa(Dataset):
    PATH = "allenai/Molmo2-SynMultiImageQA"

    @classmethod
    def download(cls, n_procs=None):
        for config_name in ['chart', 'chemical', 'circuit', 'diagram',
                            'doc', 'graphic', 'music', 'table']:
            log.info(f"Downloading Cosyn-{config_name} config")
            datasets.load_dataset_builder(cls.PATH, config_name).download_and_prepare(num_proc=n_procs)

    def __init__(self, doc_type: str, split: str, use_exp=True,
                 keep_in_memory=False, max_images=5):
        self.doc_type = doc_type
        self.use_exp = use_exp
        self.max_images = max_images
        self.split = split
        data = datasets.load_dataset(
            self.PATH, doc_type, split=split, keep_in_memory=keep_in_memory)
        if max_images is not None:
            filtered = data.filter(
                lambda x: x["num_images"] <= self.max_images,
                input_columns=["metadata"]
            )
            logging.info(f"Filtered down to {len(filtered)} {doc_type} of {len(data)} docs with images<={max_images}")
            data = filtered
        self.dataset = data

    def __len__(self):
        return len(self.dataset)

    def get(self, item, rng):
        style = f"cosyn_{self.doc_type}"
        example = self.dataset[int(item)]
        qeas = example["qa_pairs"]
        if self.use_exp:
            style += "_exp"
            message_list = [
                dict(question=q, explanation=e, answer=a, style=style) for q, e, a in
                zip(qeas["question"], qeas["explanation"], qeas["answer"])
            ]
        else:
            message_list = [
                dict(question=q, answer=a, style=style) for q, a in
                zip(qeas["question"], qeas["answer"])
            ]
        return dict(
            image=example["images"],
            message_list=message_list,
            metadata=dict(
                image_id=example["id"]
            )
        )
