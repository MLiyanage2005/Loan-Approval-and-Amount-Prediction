import json
import re

with open('ML_CW_W2151920_fixed.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace matplotlib backends
content = content.replace("matplotlib.use('Agg')  # Non-interactive backend for script execution\n", "")
content = content.replace("import matplotlib\n", "")

# Replace savefig
content = re.sub(r"plt\.savefig\([\s\S]*?\)", "plt.show()", content)
content = content.replace("plt.close()\n", "")

# Remove specific print lines regarding png saving
lines = content.split('\n')
filtered_lines = []
for line in lines:
    if "print(" in line and "saved" in line and (".png" in line or "visualization" in line):
        continue
    if "Target distribution plot saved" in line:
        continue
    filtered_lines.append(line)

content = '\n'.join(filtered_lines)

# Split by newline followed by either # === or # ---
parts = re.split(r'\n(?=# =============|# ---)', content)

cells = []
for part in parts:
    part_stripped = part.strip()
    if not part_stripped:
        continue
    
    # Format the lines for Jupyter
    cell_lines = [line + '\n' for line in part.split('\n')]
    if cell_lines:
        cell_lines[-1] = cell_lines[-1][:-1] # remove trailing newline from last line
        
    cells.append({
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': cell_lines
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

print('Granular Notebook created explicitly divided into', len(cells), 'cells!')
