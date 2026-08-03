import fitz 

def extract_pdf_text(uploaded_file):
    # Open the PDF file
    pdf_document = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    
    # Initialize an empty string to hold the extracted text
    extracted_text = ""
    
    # Iterate through each page in the PDF
    for page_num in range(pdf_document.page_count):
        page = pdf_document.load_page(page_num)
        extracted_text += page.get_text()
    
    # Close the PDF document
    pdf_document.close()
    
    return extracted_text