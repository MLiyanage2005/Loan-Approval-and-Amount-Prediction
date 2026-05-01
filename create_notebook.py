import json
import re

with open('ML_CW_W2151920_fixed.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Remove the Agg backend entirely for Jupyter
content = content.replace("matplotlib.use('Agg')  # Non-interactive backend for script execution", "")
content = content.replace("import matplotlib", "") # We still have import matplotlib.pyplot as plt

# Replace savefig with show
content = content.replace("plt.savefig('target_distributions.png', dpi=150, bbox_inches='tight')", "plt.show()")
content = content.replace("plt.savefig('base_models_evaluation.png', dpi=150, bbox_inches='tight')", "plt.show()")
content = content.replace("plt.savefig('tuning_comparison.png', dpi=150, bbox_inches='tight')", "plt.show()")
content = content.replace("plt.savefig('ensemble_evaluation.png', dpi=150, bbox_inches='tight')", "plt.show()")
content = content.replace("plt.savefig('ensemble_roc_curves.png', dpi=150, bbox_inches='tight')", "plt.show()")
content = content.replace("plt.savefig('dt1_visualization.png', dpi=150, bbox_inches='tight')", "plt.show()")
content = content.replace("plt.savefig('dt2_visualization.png', dpi=150, bbox_inches='tight')", "plt.show()")

# Remove plt.close() entirely
content = content.replace("plt.close()", "")

# Remove the print statements about saving plots
content = re.sub(r'print\([^)]*saved.*\n?', '', content)

sections = re.split(r'(# ={70,}\n)', content)

cells = []
current_cell = []

for part in sections:
    if part.startswith('# ======'):
        if current_cell:
            src = ''.join(current_cell)
            if src.strip():
                cells.append({
                    'cell_type': 'code',
                    'execution_count': None,
                    'metadata': {},
                    'outputs': [],
                    'source': current_cell
                })
        current_cell = [part]
    else:
        lines = [line + '\n' for line in part.split('\n')]
        if lines:
            lines[-1] = lines[-1][:-1]
        current_cell.extend(lines)

if current_cell:
    src = ''.join(current_cell)
    if src.strip():
        cells.append({
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': current_cell
        })

nb = {
    'cells': cells,
    'metadata': {
        'kernelspec': {
            'display_name': 'Python 3',
            'language': 'python',
            'name': 'python3'
        }
    },
    'nbformat': 4,
    'nbformat_minor': 4
}

with open('ML_CW_W2151920_fixed.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print('Notebook created!')
