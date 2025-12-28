# GPT Evolution - Frontend

This is the React-based frontend for the GPT Evolution project, built with [Vite](https://vite.dev/). It provides an interactive interface for generating text from various iterations of GPT models and comparing their outputs.

## Features

- **Model Selection**: Choose from multiple GPT model iterations (Bigram, Attention, Multi-Head, etc.).
- **Text Generation**: Input a prompt and generate text in real-time.
- **Multiselect Comparison**: Select several models at once to compare their generation quality side-by-side.
- **Dynamic Metadata**: Fetches model descriptions and display names directly from the backend.

## Setup and Running

1.  **Install Dependencies**:
    ```bash
    npm install
    ```

2.  **Start Development Server**:
    ```bash
    npm run dev
    ```
    The UI will be accessible at `http://localhost:5173`.

## Configuration

The frontend is configured to communicate with the FastAPI backend at `http://localhost:8000`. Ensure the backend server is running for the frontend to function correctly.

## Technologies Used

- **React**: UI library.
- **Vite**: Fast build tool and dev server.
- **Fetch API**: For backend communication.
- **CSS**: Custom styling for a clean, modern look.
