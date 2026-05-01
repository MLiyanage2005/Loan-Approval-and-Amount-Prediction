import json
import re

with open('ML_CW_W2151920_fixed.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace matplotlib.use('Agg') with a comment
content = content.replace("matplotlib.use('Agg')", "# matplotlib.use('Agg')  # Commented out for Jupyter")
# Replace savefig with show()
content = content.replace("plt.savefig(", "plt.show() # plt.savefig(")
# We should probably keep plt.close() if show() is used, or maybe comment it
content = content.replace("plt.close()", "# plt.close()")

# Split the content based on the section separators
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
        # Split back to lines to keep array format 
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

print('Successfully created ML_CW_W2151920_fixed.ipynb')
