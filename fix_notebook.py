import json

# Read the notebook
with open('training.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find and fix cell with execution_count 27 (index 30)
for i, cell in enumerate(nb['cells']):
    ec = cell.get('execution_count')
    if ec == 27:
        print(f"Fixing cell at index {i}")
        
        # Fix the source code - correct the indentation
        new_source = [
            'explanation = (\n',
            '    "Explanation of Loss vs Epoch Plot:\\n"\n',
            '    "The train loss curve shows how well the model learns on the training data, while the validation "\n',
            '    "loss curve shows how well it generalizes to unseen data. A steady decrease in both indicates healthy "\n',
            '    "learning. If the training loss drops while validation loss increases, it signifies overfitting. "\n',
            '    "Here, early stopping (patience=10) and restore_best_weights prevents severe overfitting."\n',
            ')\n',
            'print("\\n" + explanation + "\\n")\n',
            'with open(\'plot_explanation.txt\', \'w\') as f:\n',
            '    f.write(explanation)\n',
            '    \n',
            '# Residual Analysis\n',
            'print("Performing residual analysis...")\n',
            'y_pred_test = model.predict(X_test_scaled).flatten()\n',
            'residuals = y_test - y_pred_test\n',
            '    \n',
            'plt.figure(figsize=(10, 6))\n',
            'plt.scatter(y_pred_test, residuals, alpha=0.5)\n',
            'plt.axhline(0, color=\'r\', linestyle=\'--\')\n',
            'plt.title(\'Residuals vs Predicted Values\')\n',
            'plt.xlabel(\'Predicted Median House Value\')\n',
            'plt.ylabel(\'Residuals\')\n',
            'plt.tight_layout()\n',
            'plt.savefig(\'residuals_analysis.png\')\n',
            'plt.close()\n',
            '    \n',
            ' \n'
        ]
        
        cell['source'] = new_source
        
        # Also fix the outputs - clear them since we're re-running
        cell['outputs'] = []
        cell['execution_count'] = None
        
        print("Cell fixed!")
        break

# Save the notebook
with open('training.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook saved!")
