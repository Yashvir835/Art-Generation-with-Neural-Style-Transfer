# Art Generation with Neural Style Transfer

This project uses **Neural Style Transfer (NST)** in TensorFlow / Keras to repaint a photo in the artistic style of another image, based on [Gatys et al. (2015)](https://arxiv.org/abs/1508.06576).

Think of it like asking an AI painter to **redraw your photo using someone else's brushstrokes and colors**.

![Louvre content image merged with Monet style](images/louvre_generated.png)

---

## How It Works (In Simple Words)

1. **Two inputs make one new picture:**
   - **Content image (`C`)**: *What* is in the picture (for example, the Louvre museum).
   - **Style image (`S`)**: *How* it should look (for example, Claude Monet's painting style).
   - **Generated image (`G`)**: Starts as your content photo with a little noise, and slowly turns into the final artwork.

2. **We edit the picture instead of training the AI:**
   - Normally, a neural network updates its own weights to learn.
   - Here, the pretrained `VGG19` network (`vgg.trainable = False`) stays **locked**. It only acts as a set of eyes that looks at shapes and textures.
   - Instead, the `Adam` optimizer updates the **pixels** of `generated_image` step by step until it matches both rules below.

3. **The two rules the new image tries to follow:**
   - **Content rule (`compute_content_cost`)**: Looks at a deeper layer (`block5_conv4`) that sees big shapes (like buildings and sky) rather than tiny pixel details. Keeping this close to `C` ensures your photo stays recognizable while the surface texture changes.
   - **Style rule (`gram_matrix` & `compute_style_cost`)**: Uses a **Gram matrix** to measure *which colors and textures appear together* without caring *where* they are located. That lets the AI copy Monet's brushwork across the whole image without copying Monet's actual trees or sky.

---

## Full Generation Lifecycle

```mermaid
flowchart TD
    A["1. Load & Resize Images (400x400)"] --> B["Content Image C"]
    A --> C["Style Image S"]

    B --> D["2. Initialize Generated Image G (Content C + Uniform Noise, clipped 0..1)"]
    B --> E["3. Precompute Fixed Targets via Frozen VGG19"]
    C --> E

    E --> F["a_C: Content Layer Activations (block5_conv4)"]
    E --> G["a_S: Style Layer Activations (block1..5_conv1)"]

    D --> H["4. Start Training Loop (2501 Epochs)"]
    H --> I["Forward Pass: a_G = vgg_model_outputs(G)"]

    F --> J["compute_content_cost(a_C, a_G) -> J_content"]
    I --> J
    G --> K["compute_style_cost(a_S, a_G) via Gram Matrix -> J_style"]
    I --> K

    J --> L["total_cost: J = alpha * J_content + beta * J_style"]
    K --> L

    L --> M["Compute Gradient dJ/dG via GradientTape"]
    M --> N["Adam Optimizer Updates Pixels of G"]
    N --> O["Clip G Pixels to [0.0, 1.0]"]

    O --> P{"Every 250 Epochs?"}
    P -- Yes --> Q["Save Checkpoint to output/image_i.jpg"]
    P -- No --> R{"More Epochs Left?"}
    Q --> R

    R -- Yes --> I
    R -- No --> S["5. Final Output: Display Content, Style & Generated Image"]
```

---

## What Changing the Settings Does

| Setting | Default | If You Increase It | If You Decrease It |
|---|---|---|---|
| `alpha` | `10` | Keeps more of the original photo's look | Lets the style take over more |
| `beta` | `40` | Applies stronger paint style and colors | Makes the style effect softer |
| Early `STYLE_LAYERS` (`block1_conv1`, `block2_conv1`) | `0.2` each | Stronger, sharper local brushstrokes | Softer fine details |
| Deeper `STYLE_LAYERS` (`block4_conv1`, `block5_conv1`) | `0.2` each | Broader, softer style patterns | Less large-scale style blending |
| `learning_rate` | `0.01` | Faster changes, can look rougher | Smoother painting (pair with more `epochs`, e.g. `0.001`) |
| `epochs` | `2501` | Cleaner, more detailed result (e.g. `20000`) | Runs faster, rougher result |
| `img_size` | `400` | Sharper image (`400x400` default), slower and uses more memory | Faster, lower resolution |

---

## Files in This Repo

```text
.
├── Art_Generation_with_Neural_Style_Transfer.ipynb  # Main TensorFlow / Keras notebook
├── images/                                          # Sample photos, paintings, and diagrams
├── nst_utils.py                                     # Older TF 1.x helpers (not used by the notebook)
├── LICENSE                                          # MIT License
└── README.md
```

When you run the training loop, an `output/` folder is created automatically to save progress images every 250 epochs (`output/image_0.jpg`, `output/image_250.jpg`, ...).

---

## Quick Start

1. Install the required packages:
   ```bash
   pip install tensorflow numpy pillow matplotlib jupyter
   ```
2. Open and run the notebook:
   ```bash
   jupyter notebook Art_Generation_with_Neural_Style_Transfer.ipynb
   ```
   *(On the first run, TensorFlow automatically downloads the `VGG19` ImageNet weights.)*
3. **Use your own pictures:** Put your images inside `images/`, update the two `Image.open(...)` paths in Section 5, and rerun the notebook.

---

## References & License
- Leon A. Gatys, Alexander S. Ecker, Matthias Bethge (2015). [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576)
- Karen Simonyan, Andrew Zisserman (2015). [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/pdf/1409.1556.pdf)
- Licensed under the [MIT License](LICENSE).
