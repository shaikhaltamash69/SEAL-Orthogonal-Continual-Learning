import json

r1 = json.load(open('results/C13_pertask_selfedit_smoke_seed42_20261209_143240/run_log.json'))
r2 = json.load(open('results/C13_pertask_selfedit_smoke_seed42_20261209_143833/run_log.json'))

facts = ['fact_001', 'fact_002', 'fact_006']

print("\n=== C13 SMOKE TEST: RUN 1 vs RUN 2 (seed 42) ===\n")

for i, fact_id in enumerate(facts):
    step = r1['steps'][str(i)]
    step2 = r2['steps'][str(i)]
    
    generated_text = step['synthetic_data']
    generated_text2 = step2['synthetic_data']
    chars = len(generated_text)
    chars2 = len(generated_text2)
    
    tokens = step['metadata']['self_edit_new_tokens']
    fallback = step['metadata']['self_edit_fallback']
    hit_limit = step['metadata']['self_edit_hit_limit']
    
    sft_loss = step['loss']['sft_loss']
    sft_loss2 = step2['loss']['sft_loss']
    orth_loss = step['loss']['orth_penalty']
    
    n_correct = step['qa_correct'][fact_id]
    n_total = 5  # always 5 questions per fact
    
    match = (chars == chars2 and abs(sft_loss - sft_loss2) < 1e-6)
    
    print(f"{fact_id}:")
    print(f"  chars={chars}, tokens={tokens}, fallback={fallback}, hit_limit={hit_limit}")
    print(f"  sft_loss={sft_loss:.4f}, orth_loss={orth_loss:.6f}, qa_correct={n_correct}/{n_total}")
    print(f"  MATCH={match}")
    print()

print("=== DETERMINISM CHECK ===")
all_match = all(
    len(r1['steps'][str(i)]['synthetic_data']) == 
    len(r2['steps'][str(i)]['synthetic_data']) and
    abs(r1['steps'][str(i)]['loss']['sft_loss'] - r2['steps'][str(i)]['loss']['sft_loss']) < 1e-6
    for i in range(3)
)
print(f"All 3 facts match: {all_match}")
