# Model weights

## Backbone

Download the InternVL3.5-2B-HF backbone from Hugging Face:

- [OpenGVLab/InternVL3_5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF)

The Hugging Face repository ID can be passed directly to `--model-path`.

## ThyQC checkpoints

The repository stores the three released window student checkpoints with Git LFS.

```text
weights/
  thyqc/
    seed41_backbone_state.pt
    seed42_backbone_state.pt
    seed43_backbone_state.pt
```

Run `git lfs pull` after cloning if the checkpoint files were not downloaded automatically.

Stage 2 creates a separate residual GT-QDM checkpoint under the run output directory. Use that checkpoint for the current inference and evaluation code.
