# Example image credits

The four example images are test-set samples from two public medical VQA datasets. They are included only so the demo can be tried without downloading the datasets. All four are answered correctly by the trained models, matching the saved test predictions.

| File | Dataset | Source item | Question | Reference answer |
|---|---|---|---|---|
| `slake_xmlab124_xray.jpg` | SLAKE | `imgs/xmlab124/source.jpg` | What diseases are included in the picture? | cardiomegaly |
| `slake_xmlab102_ct.jpg` | SLAKE | `imgs/xmlab102/source.jpg` | What diseases are included in the picture? | lung cancer |
| `pathvqa_test486_heart.jpg` | PathVQA | test split, row 486 | where is this area in the body? | heart |
| `pathvqa_test45_bone.jpg` | PathVQA | test split, row 45 | is the bone expanded externally due to a gelatinous tumour? | yes |

**SLAKE.** B. Liu, L.-M. Zhan, L. Xu, L. Ma, Y. Yang and X.-M. Wu, "SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical Visual Question Answering," *Proc. IEEE ISBI*, 2021. Images taken unchanged from `imgs.zip` in the Hugging Face copy [`BoKelvin/SLAKE`](https://huggingface.co/datasets/BoKelvin/SLAKE), listed there under CC BY 4.0.

**PathVQA.** X. He, Z. Cai, W. Wei, Y. Zhang, L. Mou, E. Xing and P. Xie, "Towards Visual Question Answering on Pathology Images," *Proc. ACL-IJCNLP*, 2021. Images from the test split of the Hugging Face copy [`flaviagiammarino/path-vqa`](https://huggingface.co/datasets/flaviagiammarino/path-vqa) (dataset released under the MIT License). As that dataset card notes, the copyright of the images belongs to the publishers and authors of the source pathology textbooks and to the owners of the PEIR digital library. They are reproduced here for non-commercial educational use only.
