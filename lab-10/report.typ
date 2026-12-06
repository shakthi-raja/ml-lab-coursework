#set page(
  paper: "a4",
  margin: (x: 2cm, top: 1.6cm, bottom: 1.6cm),
  header: none,
  footer: none
)

#set text(
  font: "Liberation Sans",
  size: 10pt,
  fill: black
)

#set par(
  justify: false,
  leading: 0.55em
)

#show heading: it => [
  #v(8pt)
  #text(weight: "bold", size: 11pt, fill: black)[#it]
  #v(3pt)
]

#align(center)[
  #text(size: 12pt, weight: "bold")[Department of Computer Science & Engineering]\
  #text(size: 11pt, weight: "bold")[PES University, Bangalore]\
  #text(size: 10pt)[Machine Learning (UE24CS352A) - Semester V]\
  #v(3pt)
  #text(size: 11.5pt, weight: "bold")[Lab Report: Week 14]\
  #text(size: 10pt, weight: "bold")[CNN Image Classification - Rock, Paper, Scissors]
  #v(5pt)
]

#align(center)[
  #table(
    columns: (130pt, 210pt),
    align: (left, left),
    stroke: 0.5pt + black,
    inset: 4pt,
    [*Field*], [*Details*],
    [Student Name], [Shakthi Raja G P],
    [SRN], [PES1UG25CS843],
    [Section], [L],
    [Department], [CSE],
    [Campus], [RR Campus],
    [Course], [Machine Learning (UE24CS352A)],
  )
]

= 1. Introduction

The goal of this lab is to build and train a Convolutional Neural Network (CNN) in PyTorch to classify hand gesture images into rock, paper, or scissors. We used the Rock Paper Scissors dataset from Kaggle, containing 2,188 images organized into three class folders. In the boilerplate notebook, we loaded the data using ImageFolder, added transformations (resizing to 128x128 and tensor normalization), split the dataset 80/20 into training and test sets, implemented a 3-layer CNN with max pooling and dropout, and trained it for 10 epochs using the Adam optimizer and cross-entropy loss. We evaluated the test accuracy and verified the trained model on single image inference and a game simulation.

= 2. Model Architecture

The network is implemented in the `RPS_CNN` class and contains two main modules:

*Feature Extractor (`conv_block`):*
- Block 1: `nn.Conv2d(3, 16, kernel_size=3, padding=1)` followed by `nn.ReLU()` and `nn.MaxPool2d(2)`. Reduces image dimensions from 128x128 to 64x64.
- Block 2: `nn.Conv2d(16, 32, kernel_size=3, padding=1)` followed by `nn.ReLU()` and `nn.MaxPool2d(2)`. Reduces dimensions from 64x64 to 32x32.
- Block 3: `nn.Conv2d(32, 64, kernel_size=3, padding=1)` followed by `nn.ReLU()` and `nn.MaxPool2d(2)`. Reduces dimensions from 32x32 to 16x16.

We chose 3x3 kernels with padding of 1 so that convolutions preserve spatial dimensions, while pooling halves the resolution at each step. This allows the network to learn hierarchical spatial features (edges -> textures -> hand shapes) while remaining computationally light.

*Classifier (`fc`):*
The output of the conv block has shape (64, 16, 16), which flattens into 64 * 16 * 16 = 16,384 elements. The classifier consists of:
1. `nn.Flatten()` to reshape feature maps into a 1D vector of length 16,384.
2. `nn.Linear(16384, 256)` followed by `nn.ReLU()`.
3. `nn.Dropout(p=0.3)` to reduce overfitting by randomly zeroing 30% of activations.
4. `nn.Linear(256, 3)` producing raw logits for the 3 target classes.

#align(center)[
  #table(
    columns: (100pt, 170pt, 90pt),
    align: (left, left, center),
    stroke: 0.5pt + black,
    inset: 3.5pt,
    [*Layer*], [*Configuration*], [*Output Shape*],
    [Input], [RGB Image], [(3, 128, 128)],
    [Conv Block 1], [Conv2d(3 -> 16, 3x3, p=1) + ReLU + MaxPool(2)], [(16, 64, 64)],
    [Conv Block 2], [Conv2d(16 -> 32, 3x3, p=1) + ReLU + MaxPool(2)], [(32, 32, 32)],
    [Conv Block 3], [Conv2d(32 -> 64, 3x3, p=1) + ReLU + MaxPool(2)], [(64, 16, 16)],
    [Flatten], [Flatten tensor], [(16384)],
    [Dense Layer], [Linear(16384 -> 256) + ReLU + Dropout(0.3)], [(256)],
    [Output Layer], [Linear(256 -> 3)], [(3)],
  )
]

#pagebreak()

= 3. Training and Performance

*Hyperparameters and Setup:*
The 2,188 images were split into 1,750 training images (80%) and 438 test images (20%) using `torch.utils.data.random_split` with seed 42. Images were normalized to [-1, 1] using mean=0.5 and std=0.5.

#align(center)[
  #table(
    columns: (140pt, 220pt),
    align: (left, left),
    stroke: 0.5pt + black,
    inset: 3.5pt,
    [*Hyperparameter*], [*Value*],
    [Optimizer], [Adam],
    [Learning Rate], [0.001],
    [Loss Function], [CrossEntropyLoss],
    [Batch Size], [32],
    [Number of Epochs], [10],
    [Training Samples], [1,750 images (55 batches/epoch)],
    [Test Samples], [438 images (14 batches)],
    [Device], [CPU],
  )
]

*Loss Progression Across Epochs:*
The model was trained for 10 epochs. Each epoch performed standard forward pass, loss calculation, backward propagation, and parameter update:

#align(center)[
  #table(
    columns: (65pt, 80pt, 65pt, 80pt),
    align: (center, center, center, center),
    stroke: 0.5pt + black,
    inset: 3.5pt,
    [*Epoch*], [*Loss*], [*Epoch*], [*Loss*],
    [Epoch 1], [0.5480], [Epoch 6], [0.0491],
    [Epoch 2], [0.1763], [Epoch 7], [0.0091],
    [Epoch 3], [0.0610], [Epoch 8], [0.0078],
    [Epoch 4], [0.0361], [Epoch 9], [0.0036],
    [Epoch 5], [0.0191], [Epoch 10], [0.0021],
  )
]

*Final Test Accuracy and Testing:*
- Test Evaluation: Evaluated on 438 test images using `torch.no_grad()`. The model correctly predicted 426 out of 438 samples, achieving *97.26% test accuracy*.
- Single Image Inference: Ran inference on sample `/content/dataset/paper/0Uomd0HvOB33m47I.png` and correctly predicted 'paper'.
- Game Simulation: Evaluated two random test images (scissors vs paper); the model correctly identified both and resolved the winner as Player 1 (scissors beats paper).

= 4. Conclusion and Analysis

*Performance Evaluation:*
The model achieved strong performance, reaching 97.26% accuracy on unseen test data within 10 epochs. Training loss steadily decreased from 0.5480 to 0.0021 without signs of divergence. The convolutional features captured hand silhouettes and finger formations effectively, while the dropout layer (p=0.3) provided adequate regularization.

*Challenges Faced:*
1. Intra-class variation: Minor confusion can occur when gestures have slight finger overlap, varied hand sizes, or unusual wrist orientations against the green screen background.
2. Parameter size and CPU runtime: Flattening the 64x16x16 tensor results in 16,384 features, requiring over 4.19 million weights in the first fully connected layer. Running training on CPU took around 2.5 minutes, making batching and moderate channel sizing necessary.

*Suggestions for Improvement:*
1. Data Augmentation: Adding random horizontal flips, small rotations (+/- 15 degrees), and subtle color jitter would improve generalization across real-world photos taken under different lighting or angles.
2. Global Average Pooling: Replacing the flatten step with `nn.AdaptiveAvgPool2d((1, 1))` would compress the 64 channels into a 1x64 vector, cutting parameter count from ~4.2M to just a few thousand, drastically speeding up training and reducing overfitting.
3. Learning Rate Scheduling: Using a cosine or step scheduler would allow finer convergence in later epochs.
