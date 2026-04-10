from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_report():
    doc = Document()

    # Title
    title = doc.add_heading('PMS ML Model: Data Input Requirements', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph('This document outlines the mandatory and optional input columns required to run the Road Maintenance Treatment Classification Model.')

    # Introduction Section
    doc.add_heading('1. Overview', level=1)
    doc.add_paragraph(
        'The model is designed to predict the optimal road maintenance treatment based on pavement condition, '
        'surface distress, traffic volume, and road design parameters.'
    )

    # Table Section
    doc.add_heading('2. Required Input Columns', level=1)
    
    table = doc.add_table(rows=1, cols=4)
    table.style = 'Table Grid'
    
    # Header cells
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Feature Type'
    hdr_cells[1].text = 'Column Name'
    hdr_cells[2].text = 'Description'
    hdr_cells[3].text = 'Example Values'

    # Data Rows
    data = [
        ('Numeric', 'pci_numeric', 'Overall road condition score', '0 to 100'),
        ('Numeric', 'crack_area', 'Area of cracking (sq. m)', '0.0, 15.5, 120.0'),
        ('Numeric', 'pothole_area', 'Area of potholes (sq. m)', '0.0, 2.1, 10.4'),
        ('Numeric', 'ravelling_area', 'Area of ravelling (sq. m)', '0.0, 50.0, 300.2'),
        ('Numeric', 'cway_width', 'Carriage way width (m)', '3.0, 3.75, 7.0'),
        ('Numeric', 'pcu', 'Traffic volume (PCU)', '120, 550, 2800'),
        ('Numeric', 'crack_sealing_cost', 'Estimated cost of sealing', '0, 1500, 12000'),
        ('Categorical', 'shoulder_condition', 'Shoulder condition', 'G, F, P'),
        ('Categorical', 'cway_type', 'Pavement surface type', 'BT, CC, GR'),
        ('Categorical', 'lane', 'Lane configuration', 'SL, DL, IL')
    ]

    for f_type, name, desc, ex in data:
        row_cells = table.add_row().cells
        row_cells[0].text = f_type
        row_cells[1].text = name
        row_cells[2].text = desc
        row_cells[3].text = ex

    # Mapping Section
    doc.add_heading('3. Automatic Mapping & Aliases', level=1)
    doc.add_paragraph(
        'The system is designed to handle common naming variations automatically. If your CSV contains '
        'any of the following alternate names, they will be recognized correctly:'
    )
    
    mapping_text = (
        '• PCI: pci, rhspms_pci, PCI_Score\n'
        '• Cost: rhspms_crack_sealing_cost, crack_cost\n'
        '• Treatment: rhspms_treatment, Actual_Treatment'
    )
    doc.add_paragraph(mapping_text)

    # Important Note
    doc.add_heading('4. Critical Success Factors', level=1)
    p = doc.add_paragraph()
    run = p.add_run('IMPORTANT: ')
    run.bold = True
    p.add_run('The most powerful predictors for accurate treatment selection are PCI, Pothole Area, and Crack Sealing Cost. High-quality data in these specific columns will yield the most reliable predictions.')

    # Save
    file_name = 'MODEL_INPUT_GUIDE.docx'
    doc.save(file_name)
    print(f"Successfully generated: {file_name}")

if __name__ == "__main__":
    create_report()
