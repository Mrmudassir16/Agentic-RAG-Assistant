# How to Install and Run Ollama Locally (Offline)

Follow these steps to set up Ollama on your computer to run local, offline LLMs and connect them with your **AI Knowledge Hub** workspace.

---

## 1. Download and Install Ollama
1. Go to the official website: [https://ollama.com](https://ollama.com)
2. Click the **Download** button and select the installer for your OS (Windows).
3. Run the downloaded `OllamaSetup.exe` installer and complete the setup.
4. Once installed, Ollama will run in the background (you will see the Ollama logo icon in your Windows taskbar system tray).

---

## 2. Download a Local Model
To run queries locally, you need to download a model first. Open **PowerShell** or **Command Prompt** and run one of the following commands:

* **For Llama 3 (8B parameters - recommended default)**:
  ```bash
  ollama run llama3
  ```
* **For Gemma 2 (9B parameters)**:
  ```bash
  ollama run gemma2
  ```
* **For Mistral (7B parameters)**:
  ```bash
  ollama run mistral
  ```

---

## 3. Verify Ollama is Running
Ensure that the Ollama local server is active. You can check it by going to:
[http://localhost:11434](http://localhost:11434) in your browser. You should see:
`Ollama is running`

---

## 4. Using Ollama in the Knowledge Hub
1. Refresh the **Knowledge Hub** webpage (`127.0.0.1:10000`).
2. In the left panel under **LLM Configuration**:
   * Change **Provider** to `Ollama (Offline Local)`.
   * The **Model** dropdown will automatically detect and list all local models you have downloaded on your computer!
3. Select your model (e.g., `llama3:latest`) and start chatting! All queries will be processed completely locally on your hardware.
