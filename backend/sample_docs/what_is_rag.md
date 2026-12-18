# What is Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation, or RAG, is a technique that lets a large language model (LLM) answer questions using your own documents instead of relying only on what it memorised during training.

## Why RAG exists

LLMs have three well-known limitations. They do not know about private data such as company wikis or personal notes. Their knowledge stops at a training cutoff date. And they sometimes hallucinate, meaning they produce confident but incorrect answers. RAG addresses all three by handing the model relevant text at question time and asking it to answer from that text.

## The indexing phase

Before you can ask questions, documents must be prepared. This happens once per document.

1. Load: read the file and extract its text. A PDF yields one document per page.
2. Split: cut the text into chunks of roughly 1000 characters. Chunking matters because a small focused chunk matches a question far better than an entire book. Neighbouring chunks overlap, for example by 200 characters, so a sentence cut at a boundary still appears whole in at least one chunk.
3. Embed: an embedding model converts each chunk into a vector, a list of numbers that captures its meaning. Texts with similar meaning get vectors that are close together.
4. Store: the vectors, along with the original text and metadata such as the file name and page number, are saved in a vector database like Chroma.

## The query phase

Every time a user asks a question, the following happens.

1. The question is embedded with the same embedding model used for the documents.
2. The vector database performs a similarity search and returns the top-k closest chunks. A typical value for k is 4.
3. The chunks are inserted into a prompt as context, together with the question and an instruction such as "answer only from the context; say you don't know if the answer is missing".
4. The LLM generates an answer, and the application shows it along with the source chunks so the user can verify it.

## Key parameters to experiment with

- chunk_size: smaller chunks are more precise but may lose surrounding context; larger chunks keep context but dilute the match.
- chunk_overlap: more overlap protects against bad cuts but increases storage.
- top_k: retrieving more chunks raises the chance the answer is included but adds noise and cost.
- temperature: for factual question answering, a temperature of 0 gives the most consistent answers.

## Common failure modes

If the answer is wrong, first check retrieval. Were the right chunks returned? If not, adjust chunking or try a better embedding model. If the right chunks were retrieved but the answer is still bad, improve the prompt or use a stronger LLM. Separating retrieval problems from generation problems is the most important debugging skill in RAG.

## Beyond the basics

Advanced RAG systems add conversation memory, query rewriting, hybrid search that combines keyword and vector search, re-ranking of results with a cross-encoder, and automated evaluation of answer quality.
