import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
import matplotlib.font_manager as fm
import pandas as pd
import concurrent.futures
import multiprocessing
from contextlib import contextmanager
from pathlib import Path

import logging

matplotlib_lock = multiprocessing.Lock()
logger = logging.getLogger(__name__)



class TextRender():
    def __init__(self, train, test, val):
        self.data = {'train': train,
                     'test': test,
                     'val': val}
    
    def _render_single(self, args):
        text, output_path, font_path, font_name, font_size, figsize, bg_color, text_color = args
        
        try:
            fig, ax = plt.subplots(figsize=figsize)
            fig.patch.set_facecolor(bg_color)
            ax.set_facecolor(bg_color)
            
            font_prop = None
            if font_path and Path(font_path).exists():
                font_prop = fm.FontProperties(fname=font_path, size=font_size)
            elif font_name:
                font_prop = fm.FontProperties(family=font_name, size=font_size)
            
            ax.text(0.5, 0.5, text, 
                    fontproperties=font_prop,
                    fontsize=font_size,
                    color=text_color,
                    ha='center', 
                    va='center')  
            
            ax.axis('off')
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor=bg_color)
            plt.close()
            return {'success': True, 'path': output_path, 'text': text}
            
        except Exception as e:
            try:
                plt.close()
            except:
                pass
            return {'success': False, 'path': output_path, 'text': text, 'error': str(e)}
    
    def render_all(self, font_path=None, font_name=None, font_size=20, 
                   output_path='output', figsize=(10, 2),
                   bg_color='white', text_color='black', max_workers=None):
        
        if max_workers is None:
            max_workers = max(1, multiprocessing.cpu_count() - 1)
        
        tasks = []
        for sample_type in self.data:
            dir_path = os.path.join(output_path, sample_type)
            os.makedirs(dir_path, exist_ok=True)
            
            for i, text in enumerate(self.data[sample_type]):
                path = os.path.join(dir_path, f'image_{i}.png')
                task_args = (text, path, font_path, font_name, font_size, 
                            figsize, bg_color, text_color)
                tasks.append((task_args, sample_type))
        
        if not tasks:
            return
        
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {}
            for task_args, sample_type in tasks:
                future = executor.submit(self._render_single, task_args)
                future_to_task[future] = (task_args[0], task_args[1], sample_type)
            
            for future in concurrent.futures.as_completed(future_to_task):
                text, path, sample_type = future_to_task[future]
                try:
                    result = future.result()
                    result['selection_type'] = sample_type
                    results.append(result)
                except Exception as e:
                    results.append({
                        'success': False, 
                        'error': str(e),
                        'text': text,
                        'path': path,
                        'selection_type': sample_type
                    })
        
        csv_data = {"text": [], "path": [], "selection_type": []}
        for res in results:
            if res.get('success'):
                csv_data['text'].append(res['text'])
                csv_data['path'].append(res['path'])
                csv_data['selection_type'].append(res['selection_type'])
        
        try:
            csv_path = os.path.join(output_path, "data.csv")
            pd.DataFrame(csv_data).to_csv(csv_path, index=False)
            logger.info(f"CSV saved: {csv_path}")
        except Exception as e:
            logger.error(f"CSV save failed: {e}")
        
        success_count = sum(1 for r in results if r.get('success', False))
        total_count = len(results)
        
        if success_count < total_count:
            failed = total_count - success_count
            logger.info(f"Rendered {success_count}/{total_count}, failed: {failed}")
        
        return results
    
    def render(self, text, font_path=None, font_name=None, font_size=20, 
                      output_path='output/img1.png', figsize=(10, 2),
                      bg_color='white', text_color='black'):
        fig, ax = plt.subplots(figsize=figsize)
        
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)
        
        if font_path:
            if Path(font_path).exists():
                font_prop = fm.FontProperties(fname=font_path, size=font_size)
            else:
                logger.info(f"Font {font_path} not found. Default font used")
                font_prop = None
        elif font_name:
            font_prop = fm.FontProperties(family=font_name, size=font_size)
        else:
            font_prop = None
        
        ax.text(0.5, 0.5, text, 
                fontproperties=font_prop,
                fontsize=font_size,
                color=text_color,
                ha='center', 
                va='center')  
        
        ax.axis('off')
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor=bg_color)
        plt.close()
        

@contextmanager
def matplotlib_context(use_latex, fontsize=12, color='black'):
    with matplotlib_lock:
        # Сохраняем текущие настройки
        original_rc = {k: rcParams[k] for k in rcParams.keys()}
        
        try:
            # Применяем настройки
            rcParams['text.usetex'] = use_latex
            
            if use_latex:
                rcParams['text.latex.preamble'] = r"""
                    \usepackage{amsmath}
                    \usepackage{amssymb}
                    \usepackage{amsfonts}
                    \usepackage{mathrsfs}
                """
            
            rcParams['font.size'] = fontsize
            rcParams['text.color'] = color
            
            yield
        finally:
            # Восстанавливаем оригинальные настройки
            for k, v in original_rc.items():
                rcParams[k] = v

def _render_formula_task(args):
    """Функция для рендеринга формулы в отдельном процессе"""
    formula, filename, use_latex, dpi, fontsize, color, figsize, transparent = args
    
    try:
        # Оборачиваем формулу
        if use_latex:
            if not (formula.startswith('$') and formula.endswith('$')) and \
               not (formula.startswith('\\[') and formula.endswith('\\]')):
                wrapped_formula = f'${formula}$'
            else:
                wrapped_formula = formula
        else:
            wrapped_formula = formula
        
        # Рассчитываем размер фигуры
        base_width, base_height = figsize
        formula_length = len(formula)
        
        if formula_length > 100:
            width_multiplier = 1 + (formula_length - 100) / 500
            width = base_width * width_multiplier
            height = base_height * 1.5 if '\\\\' in formula or '\\begin{align}' in formula else base_height
            figsize = (width, height)
        
        # Создаем фигуру в контексте matplotlib
        with matplotlib_context(use_latex, fontsize, color):
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111)
            ax.axis('off')
            
            text_obj = ax.text(0.5, 0.5, wrapped_formula, 
                              fontsize=fontsize,
                              color=color,
                              horizontalalignment='center',
                              verticalalignment='center',
                              transform=ax.transAxes)
            
            if len(formula) > 150 and use_latex:
                text_obj.set_fontsize(fontsize * 0.9)
            
            plt.savefig(filename, 
                       dpi=dpi, 
                       bbox_inches='tight',
                       pad_inches=0.3,
                       transparent=transparent,
                       facecolor='white' if not transparent else 'none',
                       edgecolor='none')
            plt.close(fig)
        
        return {
            'success': True,
            'error': None,
            'filename': filename
        }
    except Exception as e:
        try:
            plt.close(fig)
        except:
            pass
        
        # Попытка рендеринга без LaTeX как fallback
        if use_latex:
            try:
                with matplotlib_context(False, fontsize, color):
                    fig = plt.figure(figsize=figsize)
                    ax = fig.add_subplot(111)
                    ax.axis('off')
                    
                    # Без LaTeX не оборачиваем в $
                    ax.text(0.5, 0.5, formula, 
                           fontsize=fontsize,
                           color=color,
                           horizontalalignment='center',
                           verticalalignment='center',
                           transform=ax.transAxes)
                    
                    plt.savefig(filename, 
                               dpi=dpi, 
                               bbox_inches='tight',
                               pad_inches=0.3,
                               transparent=transparent,
                               facecolor='white' if not transparent else 'none',
                               edgecolor='none')
                    plt.close(fig)
                
                return {
                    'success': True,
                    'error': f"Fallback without LaTeX: {str(e)}",
                    'filename': filename
                }
            except Exception as fallback_e:
                try:
                    plt.close(fig)
                except:
                    pass
                return {
                    'success': False,
                    'error': f"Original error: {str(e)}; Fallback error: {str(fallback_e)}",
                    'filename': None
                }
        
        return {
            'success': False,
            'error': str(e),
            'filename': None
        }

class LatexRenderer:
    def __init__(self, train=[], test=[], val=[], output_dir="output", dpi=300, 
                 fontsize=12, color='black', use_latex=True,
                 figsize=(10, 1), transparent=True):
        self.output_dir = output_dir
        self.dpi = dpi
        self.fontsize = fontsize
        self.color = color
        self.use_latex = use_latex
        self.figsize = figsize
        self.transparent = transparent
        
        if use_latex:
            try:
                rcParams['text.usetex'] = True
                rcParams['text.latex.preamble'] = r"""
                    \usepackage{amsmath}
                    \usepackage{amssymb}
                    \usepackage{amsfonts}
                    \usepackage{mathrsfs}
                """
                logger.info("LaTeX render turn on")
            except Exception as e:
                logger.warning(f"LaTeX setup failed: {e}")
                self.use_latex = False
                rcParams['text.usetex'] = False
        
        for dir_name in ['train', 'test', 'val']:
            os.makedirs(os.path.join(output_dir, dir_name), exist_ok=True)
        
        self.supported_formats = ['png', 'pdf', 'svg', 'jpg', 'jpeg', 'tiff', 'ps', 'eps']

        self.data = {'train': train, 'test': test, 'val': val}
    
    def render_all(self, format='png', start_index=1, max_workers=None):
        if format.lower() not in self.supported_formats:
            raise ValueError(f"Wrong format. Avaiable: {', '.join(self.supported_formats)}")
        
        if max_workers is None:
            max_workers = max(1, multiprocessing.cpu_count() - 1)
        
        logger.info(f"Render use {max_workers} proceses...")
        
        tasks = []
        for selection_type in self.data:
            for i, formula in enumerate(self.data[selection_type]):
                filename = os.path.join(self.output_dir, selection_type, f'image_{i + start_index}.{format}')
                tasks.append((
                    formula,
                    filename,
                    self.use_latex,
                    self.dpi,
                    self.fontsize,
                    self.color,
                    self.figsize,
                    self.transparent
                ))
        
        if not tasks:
            logger.warning("No expressions for render")
            return []
        
        results = []
        successful_renders = 0
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(_render_formula_task, task): (i, task[0], task[1])
                for i, task in enumerate(tasks)
            }
            
            for future in concurrent.futures.as_completed(future_to_task):
                task_idx, formula, filename = future_to_task[future]
                selection_type = os.path.basename(os.path.dirname(filename))
                global_index = int(os.path.basename(filename).split('_')[1].split('.')[0])
                
                try:
                    result = future.result()
                    if result['success']:
                        successful_renders += 1
                        results.append({
                            'formula': formula,
                            'filename': filename,
                            'success': True,
                            'index': global_index,
                            'selection_type': selection_type
                        })
                    else:
                        results.append({
                            'formula': formula,
                            'filename': None,
                            'success': False,
                            'error': result['error'],
                            'index': global_index,
                            'selection_type': selection_type
                        })
                except Exception as e:
                    results.append({
                        'formula': formula,
                        'filename': None,
                        'success': False,
                        'error': f"Process error: {str(e)}",
                        'index': global_index,
                        'selection_type': selection_type
                    })
        
        csv_data = {"formula": [], "path": [], "selection_type": []}
        for res in results:
            if res['success']:
                csv_data['formula'].append(res['formula'])
                csv_data['path'].append(res['filename'])
                csv_data['selection_type'].append(res['selection_type'])
        
        try:
            csv_path = os.path.join(self.output_dir, "data.csv")
            pd.DataFrame(csv_data).to_csv(csv_path, index=False)
            logger.info(f"CSV saved: {csv_path}")
        except Exception as e:
            logger.error(f"CSV save failed: {e}")
        
        # Выводим статистику
        total = len(tasks)
        logger.info(f"Render complete: {successful_renders}/{total} in total")
        
        return results

    def render_single(self, formula, filename=None, format='png'):
        """Рендерит одну конкретную формулу"""
        if filename is None:
            import re
            from datetime import datetime
            
            safe_name = re.sub(r'[^\w\s-]', '', formula)
            safe_name = re.sub(r'[-\s]+', '_', safe_name)
            safe_name = safe_name[:50]  
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(self.output_dir, f'formula_{safe_name}_{timestamp}.{format}')
        
        _render_formula_task((
            formula, filename, self.use_latex, self.dpi, 
            self.fontsize, self.color, self.figsize, self.transparent
        ))
        return filename
    
    def create_formula_sheet(self, formulas_per_row=2, format='pdf', filename=None):
        n_formulas = sum(len(v) for v in self.data.values())
        n_rows = (n_formulas + formulas_per_row - 1) // formulas_per_row
        
        fig_height = max(3, n_rows * 2)  
        fig = plt.figure(figsize=(10, fig_height))
        
        current_idx = 1
        for selection_type in self.data:
            for i, formula in enumerate(self.data[selection_type]):
                ax = fig.add_subplot(n_rows, formulas_per_row, current_idx)
                ax.axis('off')
                
                wrapped_formula = formula
                if self.use_latex:
                    if not (formula.startswith('$') and formula.endswith('$')):
                        wrapped_formula = f'${formula}$'
                
                ax.text(0.5, 0.5, wrapped_formula,
                       fontsize=self.fontsize * 0.8,
                       horizontalalignment='center',
                       verticalalignment='center',
                       transform=ax.transAxes)
                
                current_idx += 1
        
        if not filename:
            filename = os.path.join(self.output_dir, f'formula_sheet.{format}')
        
        plt.tight_layout(pad=2.0)
        plt.savefig(filename, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Data saved in {filename}")
        return filename


