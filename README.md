\# Smart Waste Sorting using Deep Learning



\### Vision Transformer vs. CNN Architectures for Enhanced Refuse-Derived Fuel (RDF) Quality and Circular Economy Applications



MSc Data Science Dissertation Project — University of Roehampton



\[!\[Python](https://img.shields.io/badge/Python-3.10-blue)]()

\[!\[PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)]()

\[!\[Hugging Face](https://img.shields.io/badge/🤗-Transformers-yellow)]()



\---



\## Overview



Manual waste sorting in the UK is slow, costly, and error-prone — and it directly limits the quality of \*\*Refuse-Derived Fuel (RDF)\*\*, a key energy-recovery pathway made from non-recyclable waste. In 2023 the UK exported 1.53 million tonnes of RDF simply because it lacked the domestic capacity to process it, while landfill tax reached £126/tonne in 2025.



This project builds and evaluates a \*\*Vision Transformer (ViT)\*\* for automated household waste classification, benchmarked against established CNN architectures, to explore whether deep learning can meaningfully improve sorting accuracy — and by extension, RDF quality and circular economy outcomes.



\*\*Research questions:\*\*

\- \*\*RQ1:\*\* To what extent can a ViT-based model classify household waste to improve RDF quality and support UK circular economy goals?

\- \*\*RQ2:\*\* How accurately can a ViT classify waste compared to CNN-based models (ResNet50, EfficientNetB0)?

\- \*\*RQ3:\*\* Which waste categories are hardest for the ViT to classify, and why?



\## Results



Four architectures were trained and evaluated on two datasets — \*\*TrashNet\*\* (2,527 images, 6 classes) and the \*\*Kaggle Garbage Classification dataset\*\* (15,515 images, 12 classes) — to test how dataset size and category complexity affect performance.



| Model | Params | TrashNet Accuracy | Kaggle Accuracy |

|---|---|---|---|

| \*\*ViT-Base-Patch16-224\*\* | \~85.8M | \*\*93.75%\*\* | \*\*97.86%\*\* |

| ResNet50 | \~23.5M | 92.63% | 97.05% |

| EfficientNetB0 | \~4.0M | 92.63% | 97.05% |

| SimpleCNN (from scratch, no pretraining) | 423K | 72.66% | 75.94% |



\*\*ViT came out on top on both datasets\*\*, and all three pretrained models beat the published benchmark of 96.98% (Huang et al., 2021) on the harder 12-class Kaggle dataset — despite training on a single Colab GPU rather than an 8×P100 multi-GPU setup.



The \~20-point gap between the pretrained models and the from-scratch SimpleCNN baseline (included specifically to isolate this effect) confirms just how much ImageNet pretraining contributes on relatively small, specialised datasets like these.



\### Confusion matrices



| TrashNet | Kaggle |

|---|---|

| !\[ViT TrashNet](assets/fig1\_vit\_confusion\_trashnet.png) | !\[ViT Kaggle](assets/fig6\_vit\_confusion\_kaggle.png) |



Full set of confusion matrices for all four models, on both datasets, are in \[`assets/`](assets/).



\### Where the model struggles



\- \*\*Plastic vs. metal\*\* was the most consistently confused pair across every model and both datasets — both materials can appear shiny/reflective with similar shapes, which is a genuine visual ambiguity rather than a modelling flaw.

\- \*\*Trash\*\* was the weakest category on TrashNet (only 137 training images — a clear class-imbalance effect), but the \*same\* category was classified well on the larger Kaggle dataset (104/106 correct for ViT). This directly confirms the poor TrashNet result was a data-volume problem, not an intrinsic difficulty of the category — an important finding for real-world deployment, where balanced training data can be collected.



\## Methodology



\- \*\*Models:\*\* ViT-Base-Patch16-224 (Hugging Face, ImageNet-pretrained), ResNet50 \& EfficientNetB0 (torchvision, ImageNet-pretrained), and a from-scratch SimpleCNN baseline (4 conv blocks, 423K params) to isolate the contribution of transfer learning.

\- \*\*Training:\*\* PyTorch + Hugging Face Transformers, AdamW optimiser, cross-entropy loss, GPU-accelerated on Google Colab. 70/15/15 train/val/test split.

\- \*\*Optimisation pass:\*\* Each model was tuned individually based on its own training curves (early stopping via reduced epochs for ViT, more epochs + augmentation for SimpleCNN, etc.) rather than applying blanket changes — and the results show hyperparameter changes don't always transfer even within the same task, e.g. more epochs helped SimpleCNN but hurt ResNet50 on TrashNet.

\- \*\*Evaluation:\*\* Overall accuracy plus per-category precision, recall, F1, and confusion matrices for detailed error analysis.



\## Tech stack



`Python` · `PyTorch` · `Hugging Face Transformers` · `torchvision` · `scikit-learn` · `matplotlib` / `seaborn` · `Google Colab (GPU)`



\## How to Run



This notebook was built and trained in \*\*Google Colab\*\* (for free GPU access), so it expects a Colab environment and a Google Drive to store datasets and model checkpoints. To run it yourself:



1\. Open \[`notebook/smart\_waste\_sorting\_ViT.ipynb`](notebook/smart\_waste\_sorting\_ViT.ipynb) in \[Google Colab](https://colab.research.google.com/) (File → Open notebook → GitHub, then paste this repo's URL).

2\. Download the datasets and place them in your own Google Drive (or upload directly to the Colab session when prompted):

&#x20;  - \[TrashNet](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

&#x20;  - \[Kaggle Garbage Classification dataset](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

3\. Update the dataset file paths in the early cells (currently pointed at `/content/drive/MyDrive/...`) to match your own Drive structure.

4\. Run the cells in order — `drive.mount()` will prompt you to authorise access to your own Google Drive.

5\. GPU acceleration: in Colab, go to Runtime → Change runtime type → select \*\*GPU\*\*.



\*\*Running locally instead of Colab?\*\* Install dependencies with `pip install -r requirements.txt`, download the datasets locally, and swap the `drive.mount()` / Colab upload cells for local file paths — the model, training, and evaluation code underneath is standard PyTorch and doesn't depend on Colab itself.



\## Repository structure

├── notebook/

│ └── smart\_waste\_sorting\_ViT.ipynb # Full implementation: data prep, training, evaluation

├── assets/

│ ├── fig1-4\_confusion\_trashnet.png # TrashNet confusion matrices (ViT, ResNet50, EfficientNetB0, SimpleCNN)

│ ├── fig5\_vit\_training\_curves.png # ViT loss/accuracy curves

│ └── fig6-9\_confusion\_kaggle.png # Kaggle confusion matrices (same 4 models)

└── README.md

\## Datasets



\- \[TrashNet](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) — 2,527 images, 6 classes (MIT Licence)

\- \[Kaggle Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) — 15,515 images, 12 classes



\## Real-world relevance



Improving upstream sorting accuracy reduces contamination in the RDF feedstock, which directly improves calorific value and combustion consistency — supporting the UK's circular economy goals and reducing reliance on landfill and RDF export. This project connects classification performance to that practical outcome rather than treating accuracy as an end in itself.



\## Limitations \& future work



\- No physical deployment testing — all results are on clean, curated benchmark images rather than mixed, occluded, real-world waste streams.

\- Minor preprocessing inconsistencies between the TrashNet and Kaggle training pipelines (documented in the full writeup) mean cross-dataset comparisons should be read as indicative rather than tightly controlled.

\- Future work: test more efficient ViT variants (Swin, DeiT), address the TrashNet class imbalance with targeted augmentation, and validate against real RDF calorific value data rather than relying on the literature-based link used here.



\---



\*This project was completed as part of an MSc Data Science dissertation. Full literature review, implementation details, and discussion available on request.\*



