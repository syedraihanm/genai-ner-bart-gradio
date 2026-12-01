## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:

To develop an interactive NER application that accepts user-provided text, identifies named entities such as persons, organizations, and locations using a fine-tuned NLP model, and displays the recognized entities through a user-friendly Gradio interface.

### DESIGN STEPS:
### STEP 1:

Import the required Python libraries and load the Hugging Face API key and NER endpoint from the .env file.

### STEP 2:

Create the get_completion() function to send the input text to the Hugging Face NER endpoint and process the returned entity information. Create the merge_tokens() function to combine tokenized entity words into complete entities.

### STEP 3:

Create the NER function and develop a Gradio interface with a text input box and highlighted entity output. Add example inputs and launch the application locally.

### PROGRAM:

```python
import os
import json
import requests
import gradio as gr

hf_api_key = os.environ['HF_API_KEY']
API_URL = os.environ['HF_API_NER_BASE']

def get_completion(inputs, parameters=None, ENDPOINT_URL=API_URL):
    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }
    data = {"inputs": inputs}
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.post(ENDPOINT_URL, headers=headers, data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))

def merge_tokens(tokens):
    merged_tokens = []
    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            merged_tokens.append(token)
    return merged_tokens

def ner(input):
    output = get_completion(input, parameters=None, ENDPOINT_URL=API_URL)
    merged_tokens = merge_tokens(output)
    return {"text": input, "entities": merged_tokens}

gr.close_all()
demo = gr.Interface(
    fn=ner,
    inputs=[gr.Textbox(label="Text to find entities", lines=2)],
    outputs=[gr.HighlightedText(label="Text with entities")],
    title="NER with dslim/bert-base-NER",
    description="Find entities using the `dslim/bert-base-NER` model under the hood!",
    allow_flagging="never",
    examples=[
        "My name is Andrew, I'm building DeeplearningAI and I live in California",
        "My name is Poli, I live in Vienna and work at HuggingFace"
    ]
)
demo.launch(share=True, server_port=int(os.environ['PORT3']))

```


### OUTPUT:

<img width="1131" height="597" alt="Screenshot 2026-12-01 103526" src="https://github.com/user-attachments/assets/6885681e-f2bd-4a6a-8e06-cfa1be9bd240" />



### RESULT:
Thus, a Named Entity Recognition (NER) prototype was successfully developed using a fine-tuned NLP model and deployed through the Gradio framework. The application successfully identifies entities such as Person, Organization, and Location from user-provided text through a simple interactive interface.
