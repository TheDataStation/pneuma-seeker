# Pneuma-Seeker

[![arXiv](https://img.shields.io/badge/arXiv-2603.10747-b31b1b?logo=arxiv)](https://arxiv.org/abs/2603.10747)
[![Demo](https://img.shields.io/badge/YouTube-Demo%20Video-red?logo=youtube)](https://youtu.be/ZNAhTE6n0yI)

`Pneuma-Seeker` is a human-in-the-loop system for answering questions over tabular data. The system makes its understanding of what you need explicit, as a shared state **(T, S)** that you and the system negotiate:

- **T**: the target views, i.e., the schema the answer requires (tables, columns, and what each column means).
- **S**: the script, i.e., the computation over T (filters, aggregates, rankings) that turns that data into the answer.

Questions over data are rarely fully specified up front, and what is actually needed often only becomes clear after seeing what the data contains. (T, S) is the artifact on which both sides converge: the system proposes it from the data, and you refine it until it captures what you mean.

# Getting started

Install (Python 3.12):

```bash
python -m venv .venv && .venv/bin/pip install -r src/pneuma_seeker/requirements.txt
```

Copy `.env.example` to `.env` and choose your model. One model does everything; any provider works:

```bash
MODEL=gpt-6-luna
PROVIDER=openai
OPENAI_API_KEY=...
```

Start Pneuma-Seeker:

```bash
PYTHONPATH=src .venv/bin/python -m pneuma_seeker.server.app
```

Then start the chat UI and open http://localhost:3000. The first account you create is the admin, who adds datasets (upload CSV files or connect a database) and gives other users access to them:

```bash
cd chat-ui && npm install && npm run dev
```

# Contributing

We welcome contributions! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to contribute, report issues, and submit pull requests.

# Contact

For questions or support regarding `Pneuma-Seeker`, please email: pneuma-team@googlegroups.com

# Citation

## [Pneuma-Seeker paper](https://arxiv.org/abs/2603.10747)
```
@misc{PneumaSeeker2026,
      title={Pneuma-Seeker: A Relational Reification Mechanism to Align AI Agents with Human Work over Relational Data}, 
      author={Muhammad Imam Luthfi Balaka and John Hillesland and Kemal Badur and Raul Castro Fernandez},
      year={2026},
      eprint={2603.10747},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2603.10747}, 
}
```

## [Pneuma-Seeker demo paper](https://dl.acm.org/doi/10.1145/3786335.3813215)
```
@inbook{PneumaSeekerDemo2026,
      author = {Balaka, Muhammad Imam Luthfi and Castro Fernandez, Raul},
      title = {Demonstration of Pneuma-Seeker: An Agentic System for Reifying and Fulfilling Information Needs on Tabular Data},
      year = {2026},
      isbn = {9798400724152},
      publisher = {Association for Computing Machinery},
      address = {New York, NY, USA},
      url = {https://doi.org/10.1145/3786335.3813215},
      booktitle = {Proceedings of the ACM Conference on AI and Agentic Systems},
      pages = {1199–1203},
      numpages = {5}
}
```

## [The Pneuma project paper](https://www.cidrdb.org/cidr2026/papers/p31-balaka.pdf)
```
@inproceedings{PneumaProjectCIDR2026,
      author    = {Muhammad Imam Luthfi Balaka and Raul Castro Fernandez},
      title     = {The Pneuma Project: Reifying Information Needs as Relational Schemas to Automate Discovery, Guide Preparation, and Align Data with Intent},
      booktitle = {Proceedings of the 16th Annual Conference on Innovative Data Systems Research (CIDR '26)},
      year      = {2026},
}
```
