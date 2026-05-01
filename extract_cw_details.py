import docx
import pandas as pd

doc = docx.Document('e:/ml cw/(2025)5DATA002W.2_MachineLearningDataMining_Coursework_Setting_Student_Document_Revised(v.1).docx')

with open('e:/ml cw/extracted_tables.txt', 'w', encoding='utf-8') as f:
    for i, table in enumerate(doc.tables):
        f.write(f"Table {i+1}:\n")
        data = []
        for row in table.rows:
            data.append([cell.text.strip().replace('\n', ' ') for cell in row.cells])
        
        # Simple text representation of table
        for row in data:
            f.write(" | ".join(row) + "\n")
        f.write("\n" + "="*50 + "\n\n")

print("Tables extracted to extracted_tables.txt")
