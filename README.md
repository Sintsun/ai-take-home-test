# Pantheon Lab Programming Assignment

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

**1. MLP vs CNN** (hinge, 50 epochs) — MLP is recognizable but noisier; CNN strokes look smoother.

<img src="images/compare/compare_arch_mlp_vs_cnn.png" alt="MNIST MLP vs CNN" width="700">

**2. MSE vs Hinge** (MLP, 50 epochs) — both clear 0–9; hinge looks slightly cleaner here.

<img src="images/compare/compare_loss_mse_vs_hinge.png" alt="MNIST MSE vs Hinge" width="700">

**3. 20 vs 100 epochs** (MLP, hinge) — 20 epochs still grainy; 100 epochs is sharper.

<img src="images/compare/compare_epochs_20_vs_100.png" alt="MNIST 20 vs 100 epochs" width="700">

**4. lr 1e-4 vs 5e-4** (MLP, hinge, 50 epochs) — `1e-4` cleaner; `5e-4` thicker / more distorted.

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

**1. MLP vs CNN** (hinge, 50 epochs) — MLP stays noisy / less class-structured; CNN forms clearer color structure by class.

<img src="images/compare/cifar10/compare_arch_mlp_vs_cnn.png" alt="CIFAR-10 MLP vs CNN" width="700">

**2. MSE vs Hinge** (CNN, 50 epochs) — both produce structured color samples; hinge often looks a bit sharper here.

<img src="images/compare/cifar10/compare_loss_mse_vs_hinge.png" alt="CIFAR-10 MSE vs Hinge" width="700">

**3. 20 vs 50 epochs** (CNN, hinge) — 20 epochs is blurrier; 50 epochs improves structure / color separation.

<img src="images/compare/cifar10/compare_epochs_20_vs_50.png" alt="CIFAR-10 20 vs 50 epochs" width="700">

Example wandb media panel (CNN hinge, 50 epochs):

<img src="images/wandb/cifar10_cnn_hinge_bs64_ep50_lr0.0002__jed0upa0_gen_imgs.png" alt="CIFAR-10 gen_imgs example" width="400">

---

### Answers

**1. Discriminator in a GAN**  
It distinguishes real images from generated images and helps the generator improve.

**2. noise and labels**  
noise creates variation, while labels select the digit. To generate a 5, use random noise with label 5.

**3. Production deployment**  
Test the model, package it with preprocessing, deploy it as an API, and monitor performance.

**4. Multi-GPU in PyTorch Lightning**  
Use `accelerator="gpu"`, `devices`, and `strategy="ddp"`. Lightning automatically distributes data across GPUs.

---

### Chatbot Assignment Answer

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

## What is all this?
This "programming assignment" is really just a way to get you used to
some of the tools we use every day at Pantheon to help with our research.

There are 4 fundamental areas that this small task will have you cover:

1. Getting familiar with training models using [pytorch-lightning](https://pytorch-lightning.readthedocs.io/en/latest/starter/new-project.html)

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
