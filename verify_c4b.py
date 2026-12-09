import json
import glob
import os

runs = sorted(glob.glob('results/C8b*20261207*/run_log.json'))
print(f'Found {len(runs)} C4b runs:\n')

for f in runs:
    with open(f) as fp:
        data = json.load(fp)
    
    name = os.path.basename(os.path.dirname(f))
    curriculum = data['config'].get('curriculum')
    trainable = data['steps']['0']['loss'].get('trainable_params')
    sft_loss = data['steps']['0']['loss'].get('sft_loss')
    total_steps = len(data['steps'])
    order = data.get('curriculum_order_used')
    end_time = 'yes' if data.get('end_time') else 'no'
    
    print(f'{name}:')
    print(f'  curriculum: {curriculum}')
    print(f'  trainable_params: {trainable}')
    print(f'  fact_1_sft_loss: {sft_loss:.4f}')
    print(f'  total_steps: {total_steps}')
    print(f'  curriculum_order: {order}')
    print(f'  end_time: {end_time}')
    
    # Show first 3 fact IDs from the order
    if order == "online":
        first_facts = [data['steps'][str(i)]['fact_id'] for i in range(min(3, total_steps))]
        print(f'  first_facts: {first_facts}')
    else:
        print(f'  order: {order[:3] if isinstance(order, list) else order}...')
    print()
