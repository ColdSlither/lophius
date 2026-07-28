---
icon: lucide/house
title: Home
hide:
    - navigation
    - toc
search:
    exclude: true
---

<div style="display: flex; flex-wrap: wrap; gap: 40px;" markdown>
<div style="flex: 0 1 auto;">

<img src="images/logo.png" alt="Lophius logo" width="256" height="256" />

</div>
<div style="flex: 1 1 300px; font-size: 130%;" markdown>

# Go deep.

**Lophius is a workbench for language model research.**

It gives you the convenience of GUIs when you want it,<br>
and the raw power of Python when you need it.

[:simple-github:{style="color: #181717"} &nbsp; GitHub](#){ .md-button }
[:simple-huggingface:{style="color: #FFD21E"} &nbsp; Hugging Face](#){ .md-button }
[:simple-discord:{style="color: #5865F2"} &nbsp; Discord](#){ .md-button }

</div>
</div>

<br>

## Run this in your :simple-jupyter:{style="color: #F37626"} Jupyter or :simple-googlecolab:{style="color: #F9AB00"} Colab notebook:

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
