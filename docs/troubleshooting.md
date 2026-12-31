# Troubleshooting dataset errors

Check a dataset before tuning:

```sh
rankmill validate mydata
```

`validate` lists every problem it finds in one pass. Other commands, such as `tune`, stop at the first one and put `rankmill: error:` in front of the message. Where the two word a problem differently, both messages are shown below. Paths use `/` here; Windows prints `\`.

A rejected line in `corpus.jsonl` or `queries.jsonl` can make `validate` also report `unknown corpus-id` or `unknown query-id` for judgments that point to it. Fix the JSONL errors first, then run it again.

In the qrels examples, the columns are separated by a tab.

## Files

### Missing file

```text
mydata/corpus.jsonl: missing required dataset file
mydata/qrels/train.tsv: missing required qrels file
rankmill: error: [Errno 2] No such file or directory: 'mydata/corpus.jsonl'
```

Cause: a file is absent, misnamed or in the wrong folder. The qrels files belong in the `qrels` subfolder.

```text
Before: mydata/corpus.jsonl  mydata/queries.jsonl  mydata/train.tsv
After:  mydata/corpus.jsonl  mydata/queries.jsonl  mydata/qrels/train.tsv  mydata/qrels/test.tsv
```

### Not UTF-8

```text
mydata/corpus.jsonl: dataset file is not valid UTF-8
```

Cause: the file was saved in another encoding, such as Latin-1 or UTF-16. Save it again as UTF-8.

```text
Before: encoding Latin-1
After:  encoding UTF-8
```

## corpus.jsonl and queries.jsonl

Each line is one JSON object with an `_id` and a `text`. The corpus may also have a `title`. The number after the file name is the line number.

### Invalid JSON

```text
mydata/corpus.jsonl:2 invalid JSON: Expecting property name enclosed in double quotes
```

Cause: the line is not valid JSON. The text after `invalid JSON:` comes from Python's JSON parser and depends on the mistake.

```text
Before: {'_id': 'd2', 'text': 'black coffee'}
After:  {"_id": "d2", "text": "black coffee"}
```

### Not an object

```text
mydata/corpus.jsonl:2 expected JSON object
```

Cause: the line holds valid JSON of another type, such as an array.

```text
Before: ["d2", "black coffee"]
After:  {"_id": "d2", "text": "black coffee"}
```

### Missing field

```text
mydata/corpus.jsonl:2 missing required field(s): _id
```

Cause: `_id` or `text` is absent, often because the key has another name.

```text
Before: {"id": "d2", "text": "black coffee"}
After:  {"_id": "d2", "text": "black coffee"}
```

### Bad ID

```text
mydata/corpus.jsonl:2 _id must be a string or integer
mydata/corpus.jsonl:2 _id must not be empty
mydata/corpus.jsonl:2 _id must not have leading or trailing whitespace
```

Cause: `_id` is something like `null` or a list, is blank, or has spaces around it.

```text
Before: {"_id": "d2 ", "text": "black coffee"}
After:  {"_id": "d2", "text": "black coffee"}
```

### Duplicate ID or wrong text type

```text
mydata/corpus.jsonl:3 duplicate ID 'd1'
mydata/corpus.jsonl:2 text must be a string
mydata/corpus.jsonl:2 title must be a string
rankmill: error: mydata/corpus.jsonl:2 duplicate ID or invalid text
```

Cause: an `_id` is used twice in the same file, or `text` or `title` is not a string. `tune` reports all three as `duplicate ID or invalid text`; run `validate` to see which one you have.

```text
Before: {"_id": "d2", "title": null, "text": "black coffee"}
After:  {"_id": "d2", "title": "", "text": "black coffee"}
```

### Empty file

```text
mydata/corpus.jsonl: empty file (no valid records)
rankmill: error: empty file: mydata/corpus.jsonl
```

Cause: the file has no records. `validate` also prints this when every line was rejected, so check the messages above it.

```text
Before: (no lines)
After:  {"_id": "d1", "text": "green tea leaves"}
```

## qrels/train.tsv and qrels/test.tsv

### Missing column

```text
mydata/qrels/train.tsv: qrels header is missing column(s): query-id, corpus-id, score
```

Cause: there is no header line, a column is misnamed, or the file uses commas instead of tabs.

```text
Before: query-id,corpus-id,score
After:  query-id	corpus-id	score
```

### Repeated column

```text
mydata/qrels/train.tsv:1 duplicate qrels column 'score'
```

Cause: the header names a column twice. Remove the extra column from the header and the rows.

```text
Before: query-id	corpus-id	score	score
After:  query-id	corpus-id	score
```

### Too many fields

```text
mydata/qrels/train.tsv:2 too many fields for the qrels header
```

Cause: the row has more columns than the header.

```text
Before: q1	d1	1	extra
After:  q1	d1	1
```

### Spaces around an ID

```text
mydata/qrels/train.tsv:2 corpus-id must not have leading or trailing whitespace
```

Cause: a `query-id` or `corpus-id` has a space before or after it.

```text
Before: q1	d1 	1
After:  q1	d1	1
```

### Bad score

```text
mydata/qrels/train.tsv:2 score must be a whole number, got '1.0'
mydata/qrels/train.tsv:2 score must be a whole number, got None
mydata/qrels/train.tsv:2 score 2000000 exceeds the maximum supported grade 1000000
```

Cause: the score is a decimal or a word, is missing (`None`), or is too large.

```text
Before: q1	d1	1.0
After:  q1	d1	1
```

### Unknown ID or negative score

```text
mydata/qrels/train.tsv:2 unknown query-id 'q9'
mydata/qrels/train.tsv:2 unknown corpus-id 'd9'
mydata/qrels/train.tsv:2 invalid negative grade -1 for q1, d1
rankmill: error: mydata/qrels/train.tsv:2 invalid judgment q1, d9 (unknown query or document, or a negative grade)
```

Cause: the row points to an ID that is not in `queries.jsonl` or `corpus.jsonl`, or its score is below zero. IDs must match exactly, including letter case.

```text
Before: q1	D1	1
After:  q1	d1	1
```

### Conflicting judgments

```text
mydata/qrels/train.tsv:3 conflicting judgments for q1, d1: 1 and 0
```

Cause: the same query and document appear twice with different scores. Keep one row.

```text
Before: q1	d1	1
        q1	d1	0
After:  q1	d1	1
```

### No positive judgments

```text
mydata/qrels/train.tsv: no positive judgments
rankmill: error: no positive judgments in mydata/qrels/train.tsv
```

Cause: the file has no usable row with a score above zero. `validate` also prints this when every positive row was rejected, so fix those errors first.

```text
Before: q1	d1	0
After:  q1	d1	1
```

### Train and test share a query

```text
rankmill: error: overlapping train and test query IDs: 'q2'
```

Cause: a query ID is in both `train.tsv` and `test.tsv`, even if its score is zero. `validate` does not check this, so a dataset it accepts can still fail here. Remove the query from one of the two files.

```text
Before: train.tsv has q1 and q2, test.tsv has q2
After:  train.tsv has q1, test.tsv has q2
```
