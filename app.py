# pip install flask
# pip install transformers


from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', generated_text='')

@app.route('/generate', methods=['POST'])
def generate():
    prompt = request.form['prompt']
    generator = pipeline("text-generation", model="gpt2-large")
    completion = generator(prompt, max_length=100, num_return_sequences=1)
    generated_text = completion[0]['generated_text']
    return render_template('index.html', generated_text=generated_text)

if __name__ == '__main__':
    app.run(debug=True)
