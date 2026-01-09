# QTM 447: Optimization Module

This repository contains the source code for the QTM 447 Optimization module website.

## Local Development

### Prerequisites

1.  **Quarto**: Install Quarto from [quarto.org](https://quarto.org/).
2.  **Python**: Ensure you have Python 3.8+ installed.
3.  **Dependencies**: Install the required Python packages.

```bash
pip install numpy matplotlib scipy scikit-learn jupyter
```

### Rendering the Site

To render the website locally:

```bash
quarto render
```

This will generate the static site in the `docs/` directory.

### Previewing

To preview the site with live reloading:

```bash
quarto preview
```

## GitHub Pages

This project is configured to publish to GitHub Pages from the `docs/` folder.

1.  Push the code to the `main` branch.
2.  Go to the repository settings on GitHub.
3.  Navigate to **Pages**.
4.  Under **Build and deployment**, select **Source** as "Deploy from a branch".
5.  Select the `main` branch and the `/docs` folder.
6.  Click **Save**.

## Project Structure

-   `index.qmd`: Landing page.
-   `optimization/`: Content pages (`.qmd` files).
-   `optimization/code/`: Python helper modules (`logistic.py`, `multinomial.py`, etc.).
-   `optimization/assets/`: Generated images and figures.
-   `_quarto.yml`: Quarto configuration.
