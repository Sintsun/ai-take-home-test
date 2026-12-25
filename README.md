# Pantheon Lab Programming Assignment

A conditional GAN that generates handwritten digits (MNIST) and small colour images (CIFAR-10) for a chosen class. It is built with PyTorch Lightning, configured with Hydra and logged to Weights & Biases. This repository is a completed take-home assignment: the results and answers come first, and the original brief is kept at the end.

## Contents

- [Submission notes (results)](#submission-notes-results)
- [MNIST results](#mnist-results)
- [CIFAR-10 results](#cifar-10-results)
- [How it works](#how-it-works)
- [Run it](#run-it)
- [Configuration guide](#configuration-guide)
- [Project structure](#project-structure)
- [Known issues](#known-issues)
- [Answers](#answers)
- [Chatbot Assignment Answer](#chatbot-assignment-answer)
- [Original assignment](#original-assignment)
- [Licence](#licence)

## Submission notes (results)

**W&B project:** [sintsun01-ai/Take-Home-Task](https://wandb.ai/sintsun01-ai/Take-Home-Task)

Sample grids are final `gen_imgs` logged with `wandb.Image` (fixed noise, labels 0–9, 2×5).

```bash
python run.py experiment=train_mnist_gan trainer.gpus=1
python run.py experiment=train_cifar10_gan trainer.gpus=1
```

Run / wandb / ckpt names use `datamodule.dataset_name` (e.g. `mnist_...`, `cifar10_...`).

---

## MNIST results

### Shared training setup

| Parameter  | Value                                           | Where                            |
| ---------- | ----------------------------------------------- | -------------------------------- |
| Dataset    | MNIST (resized to 32×32, normalized to [-1, 1]) | `datamodule`                     |
| Batch size | 64                                              | `datamodule.batch_size`          |
| Optimizers | Adam for G and D                                | `model.lr`, `b1=0.5`, `b2=0.999` |
| Latent dim | 100                                             | `model.latent_dim`               |
| Classes    | 10 (conditional labels)                         | `model.n_classes`                |
| Default LR | `2e-4` (unless noted)                           | `model.lr`                       |

### Ablation parameters (what we varied)

| Ablation      | Fixed                              | Varied                                                                      |
| ------------- | ---------------------------------- | --------------------------------------------------------------------------- |
| Architecture  | hinge, 50 epochs, lr=`2e-4`, bs=64 | `model.arch`: **mlp** vs **cnn** (`model/generator`, `model/discriminator`) |
| Loss          | MLP, 50 epochs, lr=`2e-4`, bs=64   | `model.loss_type`: **mse** vs **hinge**                                     |
| Epochs        | MLP, hinge, lr=`2e-4`, bs=64       | `trainer.max_epochs`: **20** vs **100**                                     |
| Learning rate | MLP, hinge, 50 epochs, bs=64       | `model.lr`: **1e-4** vs **5e-4**                                            |

### Loss curves (wandb charts)

Training / validation losses. Oscillation is normal for GANs; the longer green curve is MLP hinge 100 epochs; CNN hinge shows a larger `g_loss` spike.

**Train**

<img src="images/wandb_charts/train_losses.png" alt="MNIST train losses" width="900">

**Validation**

<img src="images/wandb_charts/val_losses.png" alt="MNIST val losses" width="900">

### Qualitative comparison (wandb gen_imgs)

**1. MLP vs CNN** (hinge, 50 epochs): MLP is recognizable but noisier; CNN strokes look smoother.

<img src="images/compare/compare_arch_mlp_vs_cnn.png" alt="MNIST MLP vs CNN" width="700">

**2. MSE vs Hinge** (MLP, 50 epochs): both clear 0–9; hinge looks slightly cleaner here.

<img src="images/compare/compare_loss_mse_vs_hinge.png" alt="MNIST MSE vs Hinge" width="700">

**3. 20 vs 100 epochs** (MLP, hinge): 20 epochs still grainy; 100 epochs is sharper.

<img src="images/compare/compare_epochs_20_vs_100.png" alt="MNIST 20 vs 100 epochs" width="700">

**4. lr 1e-4 vs 5e-4** (MLP, hinge, 50 epochs): `1e-4` cleaner; `5e-4` thicker / more distorted.

<img src="images/compare/compare_lr_1e-4_vs_5e-4.png" alt="MNIST lr comparison" width="700">

Example wandb media panel (MLP hinge, 50 epochs):

<img src="images/wandb/mnist_mlp_hinge_bs64_ep50_lr0.0002__oo9rszfq_gen_imgs.png" alt="MNIST gen_imgs example" width="400">

---

## CIFAR-10 results

Color 32×32, 10 classes (`channels=3`). Small ablation (4 runs): arch / loss / epochs. CNN is the default for this dataset.

### Shared setup

| Parameter  | Value                                       | Where                   |
| ---------- | ------------------------------------------- | ----------------------- |
| Dataset    | CIFAR-10 (32×32 RGB, normalized to [-1, 1]) | `cifar10_datamodule`    |
| Batch size | 64                                          | `datamodule.batch_size` |
| Default    | CNN + hinge + lr=`2e-4`                     | `cifar10_gan_model`     |

### Ablation (4 runs)

| Ablation     | Fixed                       | Varied               |
| ------------ | --------------------------- | -------------------- |
| Architecture | hinge, 50 epochs, lr=`2e-4` | **cnn** vs **mlp**   |
| Loss         | CNN, 50 epochs, lr=`2e-4`   | **mse** vs **hinge** |
| Epochs       | CNN, hinge, lr=`2e-4`       | **20** vs **50**     |

### Loss curves (wandb charts)

MLP keeps higher `d_loss` / `real_loss` and a collapsed-looking flat `g_loss`. CNN hinge 50 is more stable; CNN hinge 20 is noisier with rising `g_loss`. CNN MSE tends to show lower / flatter D losses on val.

**Train**

<img src="images/wandb_charts/cifar10_train_losses.png" alt="CIFAR-10 train losses" width="900">

**Validation**

<img src="images/wandb_charts/cifar10_val_losses.png" alt="CIFAR-10 val losses" width="900">

### Qualitative comparison (wandb gen_imgs)

**1. MLP vs CNN** (hinge, 50 epochs): MLP stays noisy / less class-structured; CNN forms clearer color structure by class.

<img src="images/compare/cifar10/compare_arch_mlp_vs_cnn.png" alt="CIFAR-10 MLP vs CNN" width="700">

**2. MSE vs Hinge** (CNN, 50 epochs): both produce structured color samples; hinge often looks a bit sharper here.

<img src="images/compare/cifar10/compare_loss_mse_vs_hinge.png" alt="CIFAR-10 MSE vs Hinge" width="700">

**3. 20 vs 50 epochs** (CNN, hinge): 20 epochs is blurrier; 50 epochs improves structure / color separation.

<img src="images/compare/cifar10/compare_epochs_20_vs_50.png" alt="CIFAR-10 20 vs 50 epochs" width="700">

Example wandb media panel (CNN hinge, 50 epochs):

<img src="images/wandb/cifar10_cnn_hinge_bs64_ep50_lr0.0002__jed0upa0_gen_imgs.png" alt="CIFAR-10 gen_imgs example" width="400">

---

## How it works

One generator and one discriminator are trained against each other. Both receive the class label, so the finished generator can be asked for a specific class.

```mermaid
flowchart LR
  Z["Noise<br/>100 values"] --> G["Generator<br/>MLP or CNN"]
  L["Random class label<br/>0 to 9"] --> G
  G --> F["Fake image<br/>32 x 32, range -1 to 1"]
  F --> D["Discriminator<br/>MLP or CNN"]
  L --> D
  R["Real image and its label<br/>MNIST or CIFAR-10"] --> D
  D --> S["Score for each image"]
  S --> GL["g_loss<br/>Adam updates the generator"]
  S --> DL["d_loss = real and fake parts<br/>Adam updates the discriminator"]
```

For every batch, Lightning calls the training step twice: first for the generator, then for the discriminator. The fake images are detached in the second call, so the discriminator loss does not change the generator.

| `model.loss_type` | Generator loss | Discriminator loss |
| --- | --- | --- |
| `hinge` | `-mean(D(fake))` | `mean(relu(1 - D(real))) + mean(relu(1 + D(fake)))` |
| `mse` (LSGAN) | `MSE(D(fake), 1)` | `(MSE(D(real), 1) + MSE(D(fake), 0)) / 2` |

### Networks

| Network | MLP | CNN (default) |
| --- | --- | --- |
| Generator | Label embedding joined to the noise, then linear layers 128, 256, 512, 1024 and the image, with Tanh | Linear layer to 256 x 2 x 2, then four transposed convolutions 128, 64, 32 and image channels, with Tanh |
| Discriminator | Flattened image joined to the label embedding, then three linear layers of 512 with dropout 0.4 | Label drawn as an extra image channel, then convolutions 64, 128, 256, 512, average pooling and a 1 x 1 convolution |

The CNN networks need an image size that is divisible by 16.

### Training run

```mermaid
flowchart TB
  A["run.py<br/>command line overrides"] --> B["Hydra merges configs/<br/>config.yaml, experiment, groups"]
  B --> C["src/train.py<br/>set seed, build all objects"]
  C --> D["DataModule<br/>download, resize to 32, split"]
  C --> E["MNISTGANModel<br/>generator and discriminator"]
  C --> F["Callbacks and logger"]
  D --> T["Lightning Trainer<br/>fit, then test"]
  E --> T
  F --> T
  T --> W["Loss curves and gen_imgs<br/>Weights & Biases"]
  T --> K["Checkpoints<br/>ckpts/ in the run folder"]
```

After each training epoch, the model draws one image for each label 0 to 9 from the same fixed noise. The grids can therefore be compared between epochs and between runs. They are logged only when the W&B logger is active.

The data module joins the official training and test sets and splits them again at random.

| Data set | Train | Validation | Test |
| --- | --- | --- | --- |
| MNIST | 55,000 | 5,000 | 10,000 |
| CIFAR-10 | 45,000 | 5,000 | 10,000 |

## Run it

The assignment uses Python 3.8. PyTorch Lightning is pinned to 1.5 and Hydra to 1.1.

```bash
conda create --name pantheon-py38 python=3.8
conda activate pantheon-py38
pip install -r requirements.txt

# one training, validation and test batch, no W&B account needed
python run.py experiment=train_mnist_gan debug=true logger=csv

# full runs on one GPU, logged to W&B
python run.py experiment=train_mnist_gan trainer.gpus=1
python run.py experiment=train_cifar10_gan trainer.gpus=1
```

The data sets are downloaded to `data/` on the first run. Each run gets its own folder under `logs/runs/<date>/`, which holds the resolved configuration, logs and the `ckpts/` folder.

W&B asks for a login on the first run. To work without an account, add `logger=csv` or `logger.wandb.offline=True`.

Always give an `experiment`. Running `python run.py` alone fails; see [Known issues](#known-issues).

## Configuration guide

Everything is set by the YAML files in `configs/`, and any value can be changed on the command line.

| Group | Options | Selects |
| --- | --- | --- |
| `experiment` | `train_mnist_gan`, `train_cifar10_gan` | A complete setup |
| `model` | `mnist_gan_model`, `cifar10_gan_model` | Image channels, loss, optimizer values |
| `model/generator`, `model/discriminator` | `cnn`, `mlp` | Network type |
| `datamodule` | `mnist_datamodule`, `cifar10_datamodule` | Data set |
| `trainer` | `default`, `debug`, `ddp`, `all_params` | Lightning trainer. For several GPUs use `trainer=ddp trainer.gpus=4`, because the experiments set `gpus: 0` |
| `callbacks` | `default`, `none` | Checkpoints |
| `logger` | `wandb`, `csv`, `tensorboard`, `mlflow`, `neptune`, `comet`, `many_loggers` | Where metrics go |

| Value | Default | Note |
| --- | --- | --- |
| `model.loss_type` | `hinge` | `hinge` or `mse` |
| `model.lr` | `0.0002` | Used by both optimizers |
| `model.b1`, `model.b2` | `0.5`, `0.999` | Adam betas |
| `model.latent_dim` | `100` | Length of the noise vector |
| `model.arch` | `cnn` | **Only a label** for run and checkpoint names. It does not change the network |
| `datamodule.batch_size` | `64` | |
| `trainer.max_epochs` | `10` for MNIST, `50` for CIFAR-10 | |
| `trainer.gpus` | `0` | `0` trains on the CPU |
| `seed` | `12345` | |

### Reproduce the ablations

The MNIST experiment trains the CNN for 10 epochs by default, so the comparisons above need overrides:

```bash
# MLP instead of CNN: change both networks and the label
python run.py experiment=train_mnist_gan trainer.gpus=1 trainer.max_epochs=50 \
  model/generator=mlp model/discriminator=mlp model.arch=mlp

# MSE loss with the MLP
python run.py experiment=train_mnist_gan trainer.gpus=1 trainer.max_epochs=50 \
  model/generator=mlp model/discriminator=mlp model.arch=mlp model.loss_type=mse

# Different learning rate with the MLP
python run.py experiment=train_mnist_gan trainer.gpus=1 trainer.max_epochs=50 \
  model/generator=mlp model/discriminator=mlp model.arch=mlp model.lr=0.0001

# CIFAR-10 for 20 epochs
python run.py experiment=train_cifar10_gan trainer.gpus=1 trainer.max_epochs=20
```

Runs are named `<dataset>_<arch>_<loss>_bs<batch>_ep<epochs>_lr<lr>`.

## Project structure

```text
run.py                         Entry point, loads the Hydra configuration
src/train.py                   Builds every object, trains and tests
src/models/mnist_gan_model.py  Losses, optimizers, logging, sample grids
src/models/modules/            Generators and discriminators, MLP and CNN
src/datamodules/               MNIST and CIFAR-10 loading
src/callbacks/                 W&B callbacks from the template
configs/                       Hydra configuration groups
images/                        Loss curves and sample grids used in this README
```

## Known issues

- `configs/config.yaml` selects `model: mnist_model.yaml`, which does not exist. The experiment files replace it, so pass `experiment=...` on every run.
- The test step uses the weights from the end of training, not a selected best checkpoint. The checkpoint callback monitors no metric: it saves every 10,000 steps, plus the last state.
- `callbacks=wandb` comes from the original template and expects class predictions, which a GAN does not return. Use `default`.
- Results are judged by eye and by loss curves. No image quality score such as FID is calculated.

---

## Answers

**1. Discriminator in a GAN**  
It distinguishes real images from generated images and helps the generator improve.

**2. noise and labels**  
noise creates variation, while labels select the digit. To generate a 5, use random noise with label 5.

**3. Production deployment**  
Test the model, package it with preprocessing, deploy it as an API, and monitor performance.

**4. Multi-GPU in PyTorch Lightning**  
Use `accelerator="gpu"`, `devices`, and `strategy="ddp"`. Lightning automatically distributes data across GPUs.

---

## Chatbot Assignment Answer

**3-model comparison** (task: 45-min exam stress relief for Form 1, English)

| Model | Brief observation |
| ----- | ----------------- |
| GPT-5.6 Terra | Most detailed / organised (full 45-min plan, materials, box breathing, privacy). |
| Claude Sonnet 5 | Creative (worry jar, colouring); timing less clear. |
| Gemini 3.1 Pro | Creative origami + privacy awareness; weaker on minute-by-minute structure. |

GPT best on structure / 45-minute constraint; Claude friendliest tone; GPT/Gemini clearer on privacy.

**Response-control parameters**  
`temperature`, `top-p` / `top-k`, max tokens, system prompt, stop sequences (and seed / penalties if available). Lower temperature + clear system prompt → more structured output.

**Prompt engineering**  
Template-based (fill slots), rule-based (must-follow constraints), few-shot / ML-based (show examples). Challenge: vague prompts miss timing; too many rules reduce creativity.

**RAG**  
Retrieve relevant documents first, put them in the prompt, then generate. Used in NLG to ground answers and reduce hallucination.

---

# Original assignment

> [!NOTE]
> This is the original brief. Only one dead link, to the PyTorch Lightning guide, was updated. Its statements about the code failing, and about the `TODO` marks, describe the starting template and no longer apply.

## What is all this?
This "programming assignment" is really just a way to get you used to
some of the tools we use every day at Pantheon to help with our research.

There are 4 fundamental areas that this small task will have you cover:

1. Getting familiar with training models using [pytorch-lightning](https://lightning.ai/docs/pytorch/stable/starter/introduction.html)

2. Using the [Hydra](https://hydra.cc/) framework

3. Logging and reporting your experiments on [weights and biases](https://wandb.ai/site)

4. Showing some basic machine learning knowledge

## What's the task?
The actual machine learning task you'll be doing is fairly simple! 
You will be using a very simple GAN to generate fake
[MNIST](https://pytorch.org/vision/stable/datasets.html#mnist) images.

We don't excpect you to have access to any GPU's. As mentioned earlier this is just a task
to get you familiar with the tools listed above, but don't hesitate to improve the model
as much as you can!

## What you need to do

To understand how this framework works have a look at `src/train.py`. 
Hydra first tries to initialise various pytorch lightning components: 
the trainer, model, datamodule, callbacks and the logger.

To make the model train you will need to do a few things:

- [x] Complete the model yaml config (`model/mnist_gan_model.yaml`)
- [x] Complete the implementation of the model's `step` method
- [x] Implement logging functionality to view loss curves 
and predicted samples during training, using the pytorch lightning
callback method `on_epoch_end` (use [wandb](https://wandb.ai/site)!) 
- [x] Answer some questions about the code (see the top of this README)

**All implementation tasks in the code are marked with** `TODO`

Don't feel limited to these tasks above! Feel free to improve on various parts of the model

For example, training the model for around 20 epochs will give you results like this:

<img src="images/example_train.png" alt="example train" width="400">

## Getting started
After cloning this repo, install dependencies
```yaml
# [OPTIONAL] create conda environment
conda create --name pantheon-py38 python=3.8
conda activate pantheon-py38

# install requirements
pip install -r requirements.txt
```

Train model with experiment configuration
```yaml
# default
python run.py experiment=train_mnist_gan.yaml

# train on CPU
python run.py experiment=train_mnist_gan.yaml trainer.gpus=0

# train on GPU
python run.py experiment=train_mnist_gan.yaml trainer.gpus=1
```

You can override any parameter from command line like this
```yaml
python run.py experiment=train_mnist_gan.yaml trainer.max_epochs=20 datamodule.batch_size=32
```

The current state of the code will fail at
`src/models/mnist_gan_model.py, line 29, in configure_optimizers`
This is because the generator and discriminator are currently assigned `null`
in `model/mnist_gan_model.yaml`. This is your first task in the "What you need to do" 
section.

## Open-Ended tasks (Bonus for junior candidates, expected for senior candidates)

Staying within the given Hydra - Pytorch-lightning - Wandb framework, show off your skills and creativity by extending the existing model, or even setting up a new one with completely different training goals/strategy. Here are a few potential ideas:

- **Implement your own networks**: you are free to choose what you deem most appropriate, but we recommend using CNN and their variants if you are keeping the image-based GANs as the model to train
- **Use a more complex dataset**: ideally introducing color, and higher resolution
- **Introduce new losses, or different training regimens**
- **Add more plugins/dependecy**: on top of the provided framework
- **Train a completely different model**: this may be especially relevant to you if your existing expertise is not centered in image-based GANs. You may want to re-create a toy sample related to your past research. Do remember to still use the provided framework.

## Questions

Try to prepare some short answers to the following questions below for discussion in the interview.

* What is the role of the discriminator in a GAN model? Use this project's discriminator as an example.

* The generator network in this code base takes two arguments: `noise` and `labels`.
What are these inputs and how could they be used at inference time to generate an image of the number 5?

* What steps are needed to deploy a model into production?

* If you wanted to train with multiple GPUs, 
what can you do in pytorch lightning to make sure data is allocated to the correct GPU? 

## Submission

- Using git, keep the existing git history and add your code contribution on top of it. Follow git best practices as you see fit. We appreciate readability in the commits
- Add a section at the top of this README, containing your answers to the questions, as well as the output `wandb` graphs and images resulting from your training run. You are also invited to talk about difficulties you encountered and how you overcame them
- Link to your git repository in your email reply and share it with us/make it public

# Chatbot Assignment:

To complete this assignment, please use any LLM evaluation platform or tool you are familiar with — or simply try with [Poe](https://poe.com/) — to test different models, capture their responses, and document your findings.

* Compare atleast 3 different models and provide insights on Content Quality, Contextual Understanding, Language Fluency and Ethical Considerations with examples.

* What are the parameters that can be used to control response. Explain in detail.

* Explore various techniques used in prompt engineering, such as template-based prompts, rule-based prompts, and machine learning-based prompts and provide what are the challenges and considerations in designing effective prompts with examples.

* What is retrieval-augmented generation(RAG) and how is it applied in natural language generation tasks?

## Licence

The code is based on a template under the MIT licence. See [LICENSE](LICENSE).
