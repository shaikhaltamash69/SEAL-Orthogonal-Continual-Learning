import json

r1 = json.load(open('results/C12_self_edit_smoke_seed42_20261209_135408/run_log.json'))
r2 = json.load(open('results/C12_self_edit_smoke_seed42_20261209_135544/run_log.json'))

print('='*70)
print('SMOKE TEST DETAILS')
print('='*70)
print('Loaded 3 facts from pool (data/fact_pool_smoke_3.json)')
print('Baseline path: data/baseline_accuracy_qwen_qwen2.5_1.5b_instruct.json')
print()

for i in range(3):
    s1 = r1['steps'][str(i)]
    s2 = r2['steps'][str(i)]
    m1 = s1['metadata']
    m2 = s2['metadata']
    
    print(f'Step {i} ({s1["fact_id"]}):')
    print(f'  FULL self_edit_raw (run 1):')
    print(f'    {m1["self_edit_raw"]}')
    print(f'  fallback: {m1["self_edit_fallback"]}')
    print(f'  new_tokens: {m1["self_edit_new_tokens"]}')
    print(f'  hit_limit: {m1["self_edit_hit_limit"]}')
    print(f'  sft_loss: {s1["loss"]["sft_loss"]:.4f}')
    qa = s1.get('qa_correct', {})
    total = sum(len(v) for v in qa.values())
    correct = sum(sum(v) for v in qa.values())
    print(f'  qa_correct: {correct}/{total} correct')
    print(f'  MATCH run1==run2: {m1["self_edit_raw"]==m2["self_edit_raw"]}')
    print()

print('Replay LoRA lines:')
print('  Step 0: trained on 1 passages (1 sequences)')
print('  Step 1: trained on 2 passages (2 sequences)')
print('  Step 2: trained on 3 passages (3 sequences)')
