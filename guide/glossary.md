# Glossary

Plain meanings, with the example from this project. Sorted by topic, so neighbours explain each other.

## Models

| Term | Meaning |
|---|---|
| **Token** | A word piece. `vermilion` may be two or three. A painting is about 200 of them. |
| **Parameter / weight** | One adjustable number inside the model. Inkling 2 Small has 594 billion. |
| **VLM** (vision-language model) | Reads images and text; writes text. |
| **Mixture of experts (MoE)** | Each layer has many alternative blocks ("experts"); each token uses a few. Here 8 of 384 in each of 48 layers. |
| **Active parameters** | What one token really uses: about 17 billion here. |
| **Attention** | The part of a layer that lets a token look at earlier tokens. Its matrices are **q, k, v, o** (query, key, value, output). |
| **Relative position bias** | Tells attention how far apart two tokens are. |
| **Vision tower** | Turns an image into tokens: here one per 40×40-pixel tile. |
| **Context** | Everything the model sees when it writes the next token. |
| **System prompt** | The standing instructions before the user's request: here the description of the paint language. |
| **Reasoning effort** | How much the model may think before answering. The blog used none. |
| **Quantization, NVFP4** | Storing weights with fewer bits, here about 4 instead of 16. |
| **Checkpoint** | A saved copy of the weights. |

## Training

| Term | Meaning |
|---|---|
| **Fine-tuning / post-training** | Teaching an already trained model something more. |
| **SFT** | Supervised fine-tuning: copy these examples. |
| **LoRA, adapter** | Small trainable add-ons to a frozen model. **Rank** = their width. **Alpha** = their volume knob. |
| **Frozen** | Not changed by training. |
| **Loss** | The number training pushes down. |
| **Gradient** | For each weight: which way, and how strongly, to change it. |
| **Gradient step / update** | One actual change of the weights. |
| **Learning rate** | The size of that change. Too large breaks the model; too small learns nothing. |
| **Batch** | The examples used for one update. **Gradient accumulation**: collect several small batches before one update. |
| **Epoch** | One pass over all examples. |
| **Cosine schedule / constant** | The learning rate fades out along a curve / stays the same. |
| **Overfitting, reciting** | Remembering the examples instead of learning the skill. |
| **Catastrophic forgetting** | Getting better at one thing and worse at another. Their painter forgot prose. |
| **Expert iteration, best-of-N, rejection sampling** | Make many tries, keep the best, train on them. |

## Reinforcement learning

| Term | Meaning |
|---|---|
| **Policy (π)** | The model, seen as a machine that gives probabilities to actions. |
| **Trajectory, rollout, completion, sample, try** | One complete attempt. |
| **Reward** | Its score. |
| **Verifiable reward** | A score from a check, not an opinion. |
| **Group** | Several tries at the same prompt. |
| **Baseline** | "What is normal here." In GRPO, the group's average. |
| **Advantage** | Reward minus baseline: better or worse than normal. |
| **z-score, normalising** | Subtract the mean, divide by the standard deviation. |
| **Standard deviation (std)** | The typical distance from the mean. |
| **Log-probability** | The logarithm of a probability: 0 = certain, very negative = unlikely. |
| **Policy gradient, REINFORCE** | Make good tries likelier, bad ones less likely, in proportion to the advantage. |
| **PPO** | Policy gradient with a learned baseline and **clipping** (no big jumps). |
| **GRPO** | PPO with the group average as baseline. |
| **DPO, SMPO** | Learning from pairs, "A better than B", without scores. |
| **KL penalty** | A leash: do not drift too far from the original model. Off in this project. |
| **On-policy / off-policy** | Learning from your current tries / from older or someone else's. |
| **Online / offline** | New tries are made during training / all tries were stored beforehand. |
| **Reward model** | A model trained to predict human scores. |
| **LLM judge, rubric** | An AI that scores, and its written marking instructions. |
| **Reward hacking** | Raising the score without doing the job. |
| **Entropy / mode collapse** | Variety disappears; every try looks the same. |

## Measuring

| Term | Meaning |
|---|---|
| **Held-out** | Kept away from training. |
| **Dev set / test set** | For making choices, as often as you like / for the final verdict, once. |
| **Zero-shot** | Without training or examples. |
| **pass@k** | Share of prompts where at least one of k tries succeeds. (The blog uses the word for a plain average.) |
| **Seed** | The starting number of the dice; another seed gives another run. |
| **Temperature, top_p** | How adventurous sampling is; whether to cut off unlikely tokens. |
| **Standard error, confidence interval** | How far the measured number may be from the truth. |
| **Within the noise** | A difference no bigger than chance produces. |
| **Ablation** | Change or remove one thing to see what it contributed. |
| **SigLIP2, CLIP** | Models that measure how well a picture fits a phrase. |
| **QuickDraw** | Google's drawing game; its 345 names serve as a list of objects. |

## Machinery

| Term | Meaning |
|---|---|
| **B300** | An NVIDIA data-centre GPU with 288 GB of memory. |
| **Expert parallelism (EP 2)** | Half of the experts on each of two GPUs. |
| **Mixed precision** | Most sums in 16-bit numbers. |
| **Gradient checkpointing** | Recompute instead of remember: slower, less memory. |
| **Harness** | The ordinary program around the model. |
| **Halo** | White Circle's training framework, used by the blog. |
| **Fireworks Serverless Training** | Rented training by the token: you write the loop, they own the GPUs. |
| **Renderer** | Two meanings! In the blog: the program that paints. In Fireworks' cookbook: the program that turns chat messages into the model's token format. |
