# Contributing to the AgentForge tutorials

Thanks for your interest. Reports about the notebooks, and suggestions for the tutorial text,
are welcome.

This repository keeps the AgentForge tutorials:

- `notebooks/agent_tutorial_colab.ipynb`: Tutorial 1, the anatomy of an agent;
- `tutorial2/notebooks/agent_memory_colab.ipynb`: Tutorial 2, agentic memory;
- `mini_agent/`: the 1.2.2 source that the Tutorial 2 notebook uses.

The Tutorial 1 notebook uses mini_agent 2.0.0, which lives in its own repository,
[Superionichuan/mini_agent](https://github.com/Superionichuan/mini_agent).

## Report a problem

- Open an issue with the **Bug report** template: which notebook, where you ran it, the cell
  or section, and what happened. Paste the error text if there is one.
- Search the existing issues first.
- Do not paste API keys or tokens.
- A problem with the mini_agent package itself (the command, the Python library, the one-line
  installer) belongs in the [mini_agent issues](https://github.com/Superionichuan/mini_agent/issues).

## Suggest a change

Open an issue with the **Suggestion or question** template. Say where the tutorial lost you
and what would have helped: a clearer sentence, a smaller first example, a real-world example.

## Running the notebooks yourself

The README has the links to open each notebook in Google Colab, and the steps to run it on
your computer. Both notebooks run without an API key in `offline` mode.

## Pull requests

- One topic per pull request; say what changed and why.
- Keep the notebooks in step with the text: a cell number quoted in prose must still match.
- Code and documentation are in English.

## License

The repository is under the MIT license (see [LICENSE](LICENSE)); the MIT license does not
cover the `tutorial2/` folder (see [tutorial2/README.md](tutorial2/README.md#license)).
