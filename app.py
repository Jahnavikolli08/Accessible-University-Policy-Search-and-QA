
from flask import Flask, request, jsonify, send_from_directory
from pathlib import Path
from werkzeug.utils import secure_filename
import uuid

from backend.db import (
    initialize_database,
    add_policy,
    get_all_policies,
    get_policy_by_id,
    delete_policy,
    get_policy_pages,
    save_extracted_pages,
    update_extraction_error
)

app = Flask(__name__)

from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
FRONTEND_FOLDER = BASE_DIR / "frontend"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

ALLOWED_EXTENSIONS = {"pdf"}

initialize_database()


# -------------------------------
# Helper functions
# -------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def error_response(message, status_code):
    return jsonify({
        "status": "error",
        "message": message
    }), status_code


# -------------------------------
# 1. Home API
# -------------------------------

@app.route("/", methods=["GET"])
def home():
  return send_from_directory(FRONTEND_FOLDER, "index.html")

@app.route("/<path:filename>", methods=["GET"])
def serve_static(filename):
  return send_from_directory(FRONTEND_FOLDER, filename)


# -------------------------------
# 2. Health Check API
# -------------------------------

@app.route("/api/health", methods=["GET"])
def health_check():
    try:
        get_all_policies()

        return jsonify({
            "status": "success",
            "message": "Backend and database are working properly."
        })

    except Exception:
        app.logger.exception("Health check failed")
        return error_response(
            "Backend or database connection failed.",
            500
        )


# -------------------------------
# 3. Upload Policy PDF
# -------------------------------

@app.route("/api/upload", methods=["POST"])
def upload_policy():

    if "file" not in request.files:
        return error_response("No file provided.", 400)

    file = request.files["file"]

    if not file.filename:
        return error_response("Please select a PDF file.", 400)

    if not allowed_file(file.filename):
        return error_response("Only PDF files are allowed.", 400)

    original_filename = secure_filename(file.filename)

    if not original_filename:
        return error_response("Invalid filename.", 400)

    file_header = file.stream.read(5)
    file.stream.seek(0)

    if file_header != b"%PDF-":
        return error_response("Invalid PDF file.", 400)

    stored_filename = f"{uuid.uuid4().hex}.pdf"
    file_path = UPLOAD_FOLDER / stored_filename

    try:
        file.save(file_path)

        policy_id = add_policy(
            original_filename,
            stored_filename
        )

        return jsonify({
            "status": "success",
            "message": "Policy uploaded successfully.",
            "policy_id": policy_id,
            "filename": original_filename,
            "processing_status": "uploaded"
        }), 201

    except Exception:
        if file_path.exists():
            file_path.unlink()

        app.logger.exception("PDF upload failed")

        return error_response(
            "Unable to upload policy document.",
            500
        )


# -------------------------------
# 4. Get All Policies
# -------------------------------

@app.route("/api/policies", methods=["GET"])
def list_policies():

    try:
        policies = get_all_policies()

        return jsonify({
            "status": "success",
            "total_policies": len(policies),
            "policies": policies
        })

    except Exception:
        app.logger.exception("Unable to retrieve policies")
        return error_response(
            "Unable to retrieve policy documents.",
            500
        )


# -------------------------------
# 5. Get Individual Policy
# -------------------------------

@app.route("/api/policies/<int:policy_id>", methods=["GET"])
def policy_details(policy_id):

    try:
        policy = get_policy_by_id(policy_id)

        if policy is None:
            return error_response("Policy not found.", 404)

        return jsonify({
            "status": "success",
            "policy": policy
        })

    except Exception:
        app.logger.exception("Unable to retrieve policy")
        return error_response(
            "Unable to retrieve policy details.",
            500
        )


# -------------------------------
# 6. Get Extracted Policy Pages
# -------------------------------

@app.route("/api/policies/<int:policy_id>/pages", methods=["GET"])
def policy_pages(policy_id):

    try:
        policy = get_policy_by_id(policy_id)

        if policy is None:
            return error_response("Policy not found.", 404)

        pages = get_policy_pages(policy_id)

        return jsonify({
            "status": "success",
            "policy_id": policy_id,
            "total_pages_extracted": len(pages),
            "pages": pages
        })

    except Exception:
        app.logger.exception("Unable to retrieve policy pages")
        return error_response(
            "Unable to retrieve extracted pages.",
            500
        )


# -------------------------------
# 7. Save NLP Extracted Pages
# -------------------------------

@app.route(
    "/api/policies/<int:policy_id>/pages",
    methods=["POST"]
)
def save_policy_pages(policy_id):

    if get_policy_by_id(policy_id) is None:
        return error_response("Policy not found.", 404)

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response("Invalid JSON request.", 400)

    pages = data.get("pages")

    if not isinstance(pages, list):
        return error_response(
            "Pages must be provided as a list.",
            400
        )

    try:
        save_extracted_pages(policy_id, pages)

        return jsonify({
            "status": "success",
            "message": "Extracted pages saved successfully.",
            "policy_id": policy_id,
            "total_pages_received": len(pages)
        })

    except (ValueError, KeyError, TypeError) as error:
        return error_response(str(error), 400)

    except Exception:
        app.logger.exception("Saving extracted pages failed")
        return error_response(
            "Unable to save extracted pages.",
            500
        )


# -------------------------------
# 8. Extraction Failure Status
# -------------------------------

@app.route(
    "/api/policies/<int:policy_id>/extraction-error",
    methods=["POST"]
)
def extraction_failure(policy_id):

    if get_policy_by_id(policy_id) is None:
        return error_response("Policy not found.", 404)

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response("Invalid JSON request.", 400)

    message = data.get("error")

    if not isinstance(message, str) or not message.strip():
        return error_response(
            "Please provide an extraction error message.",
            400
        )

    try:
        update_extraction_error(policy_id, message.strip())

        return jsonify({
            "status": "success",
            "message": "Extraction failure status updated."
        })

    except Exception:
        app.logger.exception("Updating extraction error failed")
        return error_response(
            "Unable to update extraction status.",
            500
        )


# -------------------------------
# 9. Delete Policy
# -------------------------------

@app.route(
    "/api/policies/<int:policy_id>",
    methods=["DELETE"]
)
def remove_policy(policy_id):

    try:
        stored_filename = delete_policy(policy_id)

        if stored_filename is None:
            return error_response("Policy not found.", 404)

        file_path = UPLOAD_FOLDER / stored_filename

        if file_path.exists():
            file_path.unlink()

        return jsonify({
            "status": "success",
            "message": "Policy deleted successfully."
        })

    except Exception:
        app.logger.exception("Policy deletion failed")
        return error_response(
            "Unable to delete policy.",
            500
        )


# -------------------------------
# 10. Ask Question API
# -------------------------------

@app.route("/api/ask", methods=["POST"])
def ask_question():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response(
            "Please provide a valid JSON request.",
            400
        )

    question = data.get("question")

    if not isinstance(question, str) or not question.strip():
        return error_response(
            "Question cannot be empty.",
            400
        )

    # NLP integration will be connected here.
    # Actual answers must come from verified policy documents.

    return jsonify({
        "status": "pending",
        "message": "Question received. NLP integration is pending.",
        "question": question.strip()
    }), 503


# -------------------------------
# 11. File Size Error
# -------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return error_response(
        "File size exceeds the 20 MB limit.",
        413
    )


# -------------------------------
# Run Application
# -------------------------------

if __name__ == "__main__":
    app.run(debug=True)
