"""Specimen segmentation (vision Module 2): SAM 2 pre-annotation, mask checking, U-Net training.

    selection.py   which photos to annotate          proposals.py   SAM 2 draft masks
    bundle.py      split the saved masks for training
    unet.py        the model                         train.py       data, metrics, training loop

The saved masks are mostly unchecked SAM 2 drafts (see bundle.py): scores against them measure agreement, not
accuracy. Nothing is imported here, so that importing the package stays cheap.
"""
