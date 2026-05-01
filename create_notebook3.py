import json

with open('ML_CW_W2151920_fixed.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

cleaned_lines = []
for line in lines:
    if "matplotlib.use" in line or "import matplotlib\n" in line: continue
    if "Target distribution plot saved" in line: continue
    if "print(" in line and "saved" in line and (".png" in line or "visualization" in line): continue
    
    if "plt.savefig" in line:
        cleaned_lines.append("plt.show()\n")
        continue
    if "plt.close" in line:
        continue
    cleaned_lines.append(line)

cells = []
buffer = []
in_plot_context = False
pending_blank_lines = []

for line in cleaned_lines:
    is_blank = (line.strip() == "")
    if is_blank:
        pending_blank_lines.append(line)
        continue
        
    is_unindented = (not line.startswith(' ') and not line.startswith('\t'))
    
    # Enter plot context
    if "plt.subplots" in line or "plt.figure" in line or "plot_tree(" in line:
        in_plot_context = True
        
    # Flush condition
    # If the current line is unindented, and we've had blank lines, and we are not middle of a plot block
    if is_unindented and pending_blank_lines and not in_plot_context:
        src = "".join(buffer).strip()
        if src:
            cells.append([l for l in buffer])
        buffer = []
        pending_blank_lines = []
    else:
        # Append any blank lines back if we didn't flush
        buffer.extend(pending_blank_lines)
        pending_blank_lines = []
        
    buffer.append(line)
    
    # Exit plot context and flush immediately
    if "plt.show()" in line:
        in_plot_context = False
        cells.append([l for l in buffer])
        buffer = []

if buffer:
    cells.append(buffer)

final_cells = []
for c in cells:
    src = "".join(c).strip()
    if src:
        while c and c[-1].strip() == "":
            c.pop()
        final_cells.append({
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': c
        })

nb = {
    'cells': final_cells,
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4,
    'nbformat_minor': 4
}
with open('ML_CW_W2151920_fixed.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print(f"Created highly fragmented notebook with {len(final_cells)} cells")
