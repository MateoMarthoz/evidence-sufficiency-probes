# %%
from datasets import load_dataset

dataset = load_dataset("hotpot_qa", "distractor")

print(dataset)

# %%
train_data = dataset["train"]
val_data = dataset["validation"]

print(train_data[0])
print(val_data[0])

# %%
for key, value in train_data[0].items():
    print(key, ":", value)

# %%
for key, value in train_data[0]['supporting_facts'].items():
    print(key, ":", value)

for key, value in train_data[0]['context'].items():
    print(key, ":", value)

# %%
print(len(train_data))

# %%
from collections import Counter
import matplotlib.pyplot as plt

supporting_facts_count = Counter()

for example in train_data:
    num_supporting_facts = len(example['supporting_facts']['sent_id'])
    supporting_facts_count[num_supporting_facts] += 1

for count, freq in supporting_facts_count.items():
    print(f"Number of supporting facts: {count} — Occurrences: {freq}")

x, y = zip(*sorted(supporting_facts_count.items()))
plt.bar(x, y)
plt.xlabel("Number of supporting facts")
plt.ylabel("Occurrences")
plt.show()

# %%
x_vals = []
y_vals = []

for example in train_data:
    num_context_sentences = sum(len(sent_list) for sent_list in example['context']['sentences'])
    num_supporting_facts = len(example['supporting_facts']['sent_id'])
    x_vals.append(num_context_sentences)
    y_vals.append(num_supporting_facts)

plt.scatter(x_vals, y_vals, alpha=0.3)
plt.xlabel("Number of sentences in context")
plt.ylabel("Number of supporting facts")
plt.title("Supporting facts vs. total context sentences")
plt.show()

# %% Count of examples with gold more than or equal to context sentences
more_count = 0
equal_count = 0
equal_set_count = 0
for ex in train_data:
    num_context_sentences = sum(len(sent_list) for sent_list in ex['context']['sentences'])
    num_supporting_facts = len(ex['supporting_facts']['sent_id'])
    if num_supporting_facts > num_context_sentences:
        more_count += 1
    elif num_supporting_facts == num_context_sentences:
        equal_count += 1
        context_sentence_set = {
            sentence
            for doc_sentences in ex['context']['sentences']
            for sentence in doc_sentences
        }
        gold_sentence_set = set()
        for title, sent_id in zip(
            ex['supporting_facts']['title'],
            ex['supporting_facts']['sent_id'],
        ):
            if title in ex['context']['title']:
                title_idx = ex['context']['title'].index(title)
                if sent_id < len(ex['context']['sentences'][title_idx]):
                    gold_sentence_set.add(ex['context']['sentences'][title_idx][sent_id])
        if context_sentence_set == gold_sentence_set:
            equal_set_count += 1
print("More count: ", more_count)
print("Equal count: ", equal_count)
print("Equal count with matching sentence sets: ", equal_set_count)


# %% Duplicate sentences in context
count = 0
same_title_count = 0
eg = []
for example in train_data:
    all_sentences = [
        s for doc_sentences in example['context']['sentences']
        for s in doc_sentences
    ]
    has_same_title_dup = any(
        len(doc_sentences) != len(set(doc_sentences))
        for doc_sentences in example['context']['sentences']
    )
    if len(all_sentences) != len(set(all_sentences)):
        count += 1
        eg.append(example)
    if has_same_title_dup:
        same_title_count += 1
print("Examples with duplicate sentences: ", count)
print("Examples with duplicate sentences under the same title: ", same_title_count)

context = eg[0]["context"]
for title, doc_sentences in zip(context["title"], context["sentences"]):
    print()
    print(f"{title}:")
    for sentence in doc_sentences:
        print(sentence)

all_sentences = []
index_to_title = []
for title, doc_sentences in zip(context["title"], context["sentences"]):
    for sentence in doc_sentences:
        all_sentences.append(sentence)
        index_to_title.append(title)

indices_by_sentence = {}
for i, sentence in enumerate(all_sentences):
    indices_by_sentence.setdefault(sentence, []).append(i)
duplicate_sentences = {
    sentence: indices
    for sentence, indices in indices_by_sentence.items()
    if len(indices) > 1
}
print()
print("Duplicate sentences:")
for sentence, indices in duplicate_sentences.items():
    locations = [(i, index_to_title[i]) for i in indices]
    print(locations, sentence)

# %% Gold missing from context
missing_count = 0
eg = []
for example in train_data:
    context_titles = example['context']['title']
    context_sentences = example['context']['sentences']
    for title, sent_id in zip(
        example['supporting_facts']['title'],
        example['supporting_facts']['sent_id'],
    ):
        if title not in context_titles:
            missing_count += 1
            eg.append(example)
            break
        title_idx = context_titles.index(title)
        if sent_id >= len(context_sentences[title_idx]):
            missing_count += 1
            eg.append(example)
            break
print("Examples with gold missing from context: ", missing_count)

context = eg[0]["context"]
for title, doc_sentences in zip(context["title"], context["sentences"]):
    print()
    print(f"{title}:")
    for sentence in doc_sentences:
        print(sentence)

print()
print("Missing from context:")
for title, sent_id in zip(
    eg[0]["supporting_facts"]["title"],
    eg[0]["supporting_facts"]["sent_id"],
):
    if title not in context["title"]:
        print((title, sent_id), "title not in context")
    else:
        title_idx = context["title"].index(title)
        if sent_id >= len(context["sentences"][title_idx]):
            print((title, sent_id), f"sent_id {sent_id} out of range")

# %%
