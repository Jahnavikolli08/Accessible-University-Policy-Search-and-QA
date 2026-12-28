# Accessible University Policy Search & QA

**A centralized, document-based question-answering system for accessing official university policies.**

🌐 Live Website: [ https://university-policy-qa.onrender.com ]

## Overview

University policies and academic regulations are often distributed across multiple PDF documents, making it difficult for students to find specific information quickly.

Accessible University Policy Search & QA is designed to simplify this process by allowing students to ask questions in natural language and retrieve relevant information directly from official university policy documents.

The platform focuses on providing reliable, document-grounded responses along with source document references and page numbers, enabling students to verify the information.

## Problem Statement

Students often spend considerable time searching through lengthy policy documents to understand academic rules, examination eligibility, attendance requirements, and other university regulations.

A centralized search and question-answering platform can make this information easier to access and understand.

## Objectives

- Provide centralized access to official university policy documents.
- Enable students to search policies using natural-language questions.
- Retrieve relevant information from multiple PDF documents.
- Provide source document names and page-level references.
- Improve accessibility of academic and administrative information.
- Avoid unsupported answers when relevant information is unavailable in the documents.

## Key Features

- **Centralized Policy Access:** Organize official university policy documents in one platform.
- **PDF Document Processing:** Extract and process text from uploaded policy documents.
- **Natural Language Queries:** Allow students to ask questions in everyday language.
- **Intelligent Information Retrieval:** Identify relevant policy sections using NLP techniques.
- **Source-Based Responses:** Display relevant document names and page numbers.
- **Reliable Information Access:** Indicate when the available documents do not contain relevant information.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | Flask |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Natural Language Processing | TF-IDF, Cosine Similarity |
| Document Format | PDF |
| Version Control | Git, GitHub |

## System Workflow

1. Official university policy documents are uploaded to the platform.
2. Text is extracted from the PDF documents while preserving page numbers.
3. Extracted text is cleaned, processed, and organized.
4. A student submits a question through the platform.
5. The NLP module searches for relevant information across the available policy documents.
6. The system retrieves matching content along with its source document and page number.
7. The relevant information is presented to the student, with an indication when supporting information cannot be found.

## Expected Outcome

A centralized and accessible platform that helps students find, understand, and verify university policy information without manually searching through multiple PDF documents.

The system aims to make academic policy information more searchable, transparent, and accessible.
