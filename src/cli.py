from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.generator import RandomMathExpression
from core.render import LatexRenderer

import pandas as pd
import typer


app = typer.Typer(help="Small app for generation OCR")


@app.command()
def latex_generation(n_train: int, n_test: int, n_val: int,
                     output_dir='output', strategy='total'):
    """Generate random LaTeX expressions  and render them
      """
    gen = RandomMathExpression()
    typer.echo('Start sample generation')
    train = gen.generate(n_train, strategy=strategy)
    typer.echo('Start val sample generation')
    val = gen.generate(n_val, strategy=strategy)
    typer.echo('Start test sample generation')
    test = gen.generate(n_test, strategy=strategy)

    typer.echo('All samples generated')

    render = LatexRenderer(train, test, val, figsize=(0.1, 0.1),
                           transparent=False)
    render.render_all()
    typer.echo(f"Render complete. Result located in <{output_dir}> directory")


if __name__ == '__main__':
    app()



