"""Keyboard menus in terminals, numbered options for basic consoles and redirected input."""

from __future__ import annotations

import sys

import typer

from .ui import console


def interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def select(message: str, choices: list[tuple[str, str]], default: str | None = None) -> str:
    if interactive():
        import questionary

        result = questionary.select(
            message,
            choices=[questionary.Choice(label, value=value) for value, label in choices],
            default=default,
        ).ask()
        if result is None:
            raise typer.Abort()
        return result
    console.print(message)
    for index, (_, label) in enumerate(choices, 1):
        console.print(f"  {index}. {label}", markup=False)
    preferred = next((i for i, (value, _) in enumerate(choices, 1) if value == default), 1)
    while True:
        index = typer.prompt("Choose an option", default=preferred, type=int)
        if 1 <= index <= len(choices):
            return choices[index - 1][0]
        console.print("Choose one of the option numbers shown above.")


def providers_menu() -> list[str]:
    import os

    unavailable = os.name == "nt" or sys.version_info < (3, 12)
    choices = [
        ("kaggle", "Kaggle — weekly GPU allocation"),
        ("colab", "Google Colab — experimental; Linux/macOS + Python 3.12+"),
        ("modal", "Modal — monthly compute credits"),
        ("local", "This computer — CPU / own GPU"),
    ]
    if interactive():
        import questionary

        result = questionary.checkbox(
            "Select providers (arrows to move, Space to toggle, Enter to continue)",
            choices=[
                questionary.Choice(
                    label,
                    value=name,
                    checked=not (name == "colab" and unavailable),
                    disabled="Unavailable on this host; configure on a compatible VPS/WSL"
                    if name == "colab" and unavailable
                    else None,
                )
                for name, label in choices
            ],
            validate=lambda selected: bool(selected) or "Select at least one provider",
        ).ask()
        if result is None:
            raise typer.Abort()
        return result
    available = [(name, label) for name, label in choices if name != "colab" or not unavailable]
    console.print("Select providers (multiple selections allowed):")
    for index, (_, label) in enumerate(available, 1):
        console.print(f"  {index}. {label}", markup=False)
    if unavailable:
        console.print("Google Colab is unavailable on this host; use compatible Linux/macOS or WSL.")
    default = ",".join(str(i) for i in range(1, len(available) + 1))
    while True:
        raw = typer.prompt("Enter option numbers separated by commas", default=default)
        try:
            indices = list(dict.fromkeys(int(value.strip()) for value in raw.split(",")))
            if not indices or any(i < 1 or i > len(available) for i in indices):
                raise ValueError
            return [available[i - 1][0] for i in indices]
        except ValueError:
            console.print("Choose only the option numbers shown above.")
