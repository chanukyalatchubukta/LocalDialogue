# Training notes

LocalDialogue grew from an 11.4M-parameter decoder to 150,355,200 parameters. The expansion duplicated channels with compensating weight scaling and initialized new residual blocks as identity maps. The model kept its byte-level tokenizer. Supervised training scored assistant replies and masked the prompt.

## Development roadmap

| Phase | Work |
| --- | --- |
| Tensor foundations | Network training and gradients in foundations.py |
| Mathematics | Linear and nonlinear regression |
| Language modeling | Character and token bigram baselines |
| Tokenization | Train-only byte-level BPE |
| Attention | Masked scaled dot-product attention |
| Transformer | Decoder implementation in model.py |
| Small-scale training | Four-layer starter model |
| Optimized pretraining | AdamW, accumulation and checkpoint recovery |
| GPU scaling | Expansion of the trained decoder in upgrade_chat.py |
| Evaluation | Perplexity, instruction probes and response checks |
| Conversation tuning | Role-tagged dialogue and everyday examples |
| Deployment | Loopback chat server and browser client |

At the expansion stage the model selected 31 correct options on 100 SciQ questions, up from 22 on the earlier model. Both produced zero exact reference answers in free generation. These scores describe an intermediate training run. The final model received additional training on definitions, explanations, everyday situations, activities and sports.

## Data sources

- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) and [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) supplied pretraining text.
- [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) and [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) supplied instructions and dialogue.
- Johannes Welbl, Nelson F. Liu and Matt Gardner supplied the [SciQ dataset](https://huggingface.co/datasets/allenai/sciq), distributed under CC BY-NC 3.0.
- Princeton WordNet 3.0 supplied dictionary entries and training glosses. See the [WordNet license](../data/wordnet/LICENSE).
- Project-authored examples in the data directory cover everyday questions and activities.

The linked dataset cards document source terms. The local training pipeline uses the original corpora and intermediate checkpoints. The repository includes the final inference weights separately. Several conversation exercises use templated examples, and performance on practiced topics can overstate generalization.
