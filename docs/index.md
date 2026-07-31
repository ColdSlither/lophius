---
icon: lucide/house
title: Home
hide:
    - navigation
    - toc
search:
    exclude: true
---

<style>
    h1 {
        display: none;
    }

    .fake-h1 {
        font-size: 1.875em;
        font-weight: 700;
    }

    .fake-h2 {
        font-size: 1.5em;
        font-weight: 700;
    }

    .link-buttons {
        font-size: 90%;
    }

    .link-buttons a {
        margin-bottom: 0.5em;
    }

    .features {
        display: flex;
        flex-wrap: wrap;
        column-gap: 60px;
    }

    .features > div {
        flex: 1 1 300px;
    }

    .features > div > ul {
        margin-top: 0 !important;
        margin-bottom: 0 !important;
    }

    .features li {
        margin-bottom: 1em !important;
    }

    @media screen and (max-width: 55em) {
        #tagline-break {
            display: none;
        }
    }
</style>

<div style="display: flex; flex-wrap: wrap; gap: 40px;" markdown>
<div style="flex: 0 1 auto;">

<img src="images/logo.png" alt="Lophius logo" width="256" height="256" />

</div>
<div style="flex: 1 1 400px; font-size: 130%;" markdown>

<div class="fake-h1">Go deep.</div>

**Lophius is a workbench for language model research.**

It gives you the convenience of GUIs when you want it,<br id="tagline-break">
and the raw power of Python when you need it.

<div class="link-buttons" markdown>
[:simple-github:{style="color: #181717"} &nbsp; GitHub](#){ .md-button }
[:simple-huggingface:{style="color: #FFD21E"} &nbsp; Hugging Face](#){ .md-button }
[:simple-discord:{style="color: #5865F2"} &nbsp; Discord](#){ .md-button }
</div>

</div>
</div>

<br>
<div class="fake-h2" markdown>Run this in your :simple-jupyter:{style="color: #F37626"} Jupyter or :simple-googlecolab:{style="color: #F9AB00"} Colab notebook:</div>

```bash
%pip install lophius
```

```python
import lophius
lophius.init()
```

```python
model = lophius.load("Qwen/Qwen3.5-4B")

# Displaying the model object brings up the GUI in the cell output!
# Different object types have different GUIs.
model
```

[:lucide-arrow-right: &nbsp; See the Tutorial](tutorial){ .md-button .md-button--primary }

<br>
<div class="fake-h2" markdown>Features</div>

<div class="features" markdown>
<div markdown>

- [x] **Load multiple models simultaneously**, to compare and perform batch operations on them
- [x] View **model statistics**, **architecture**, and **edit model configuration** with live reload
- [x] View **tokenizer information**, **edit chat template**, view and search **vocabulary**, and **edit tokenizer configuration** with live reload
- [x] **Direct links to source code** for any module
- [x] **Chat** with one or multiple loaded models whenever you want
- [x] Load and manage **prompt datasets** graphically
- [x] Batch inference with automatic **optimal batch size determination** for your system

</div>
<div markdown>

- [x] Load and splice missing data streams into output objects **with the click of a button**
- [x] Custom `LogitsProcessor` for **memory-efficient logit data capture**
- [x] View **logits, probabilities, and entropy** for any token position
- [x] Visualize **attention scores** for any layer and attention head
- [x] Visualize **first-token hidden states** in 2D or 3D, using the dimensionality-reduction method of your choice (PCA, t-SNE, UMAP, or PaCMAP)
- [x] Easily access **raw Transformers/PyTorch objects** when needed
- [x] **[Fully documented](reference), 100% type-annotated API**

</div>
</div>

<div class="fake-h2" markdown>Potential future features</div>

<div class="features" markdown>
<div markdown>

- [ ] Quantized model loading with bitsandbytes
- [ ] Visualization of non-standard attention mechanisms
- [ ] Load and use sparse autoencoders
- [ ] Load, fit, and use Jacobian lenses
- [ ] Multimodal inference
- [ ] Obtain input/output residuals at any module position, not just after each layer

</div>
<div markdown>

</div>
</div>
