import json

with open('results/C12_self_edit_smoke_seed42_20261208_175251/run_log.json') as f:
    d = json.load(f)

print("=" * 70)
print("SELF_EDIT_RAW for first 3 facts")
print("=" * 70)
for i in [0, 1, 2]:
    step = d['steps'][str(i)]
    fact_id = step['fact_id']
    raw = step['metadata']['self_edit_raw']
    print(f'\nStep {i} ({fact_id}):')
    print(raw)

print("\n" + "=" * 70)
print("METADATA for first 3 facts")
print("=" * 70)
for i in [0, 1, 2]:
    step = d['steps'][str(i)]
    meta = step['metadata']
    print(f'\nStep {i} ({step["fact_id"]}):')
    print(f'  fallback: {meta["self_edit_fallback"]}')
    print(f'  new_tokens: {meta["self_edit_new_tokens"]}')
    print(f'  hit_limit: {meta["self_edit_hit_limit"]}')
    print(f'  include_passage: {meta["self_edit_include_passage"]}')

print("\n" + "=" * 70)
print("LOSS/ACCURACY for first 3 facts")
print("=" * 70)
for i in [0, 1, 2]:
    step = d['steps'][str(i)]
    loss = step.get('loss', {})
    print(f'\nStep {i} ({step["fact_id"]}):')
    print(f'  sft_loss: {loss.get("sft_loss", "N/A")}')
    print(f'  mean_accuracy: {step.get("mean_accuracy", "N/A")}')
    qa_correct = step.get('qa_correct', {})
    if qa_correct:
        print(f'  qa_correct summary: {len([v for vals in qa_correct.values() for v in vals if v == 1])}/{len([v for vals in qa_correct.values() for v in vals])} correct')
