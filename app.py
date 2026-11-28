
from flask import Flask, render_template, request
import pdfplumber
import io

from predict import predict

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        resume_text = request.form.get("resume_text", "").strip()
        job_description = request.form.get("job_description", "").strip()

        resume_pdf = request.files.get("resume_pdf")

        try:

            # Extract text from uploaded PDF
            if resume_pdf and resume_pdf.filename:

                if not resume_pdf.filename.lower().endswith(".pdf"):
                    raise ValueError("Please upload a PDF file.")

                pdf_bytes = io.BytesIO(resume_pdf.read())

                with pdfplumber.open(pdf_bytes) as pdf:
                    extracted_text = []

                    for page in pdf.pages:
                        page_text = page.extract_text()

                        if page_text:
                            extracted_text.append(page_text)

                resume_text = "\n".join(extracted_text).strip()

                if not resume_text:
                    raise ValueError(
                        "Could not extract text from this PDF. "
                        "Please upload a text-based PDF or enter resume text."
                    )

            if not resume_text:
                raise ValueError("Please upload a resume PDF or enter resume text.")

            if not job_description:
                raise ValueError("Please enter the job description.")

            # Run machine learning prediction
            result = predict(resume_text, job_description)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        result=result,
        error=error
    )


@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        result=None,
        error="File is too large. Maximum allowed size is 10 MB."
    ), 413


if __name__ == "__main__":
    app.run(debug=True)
