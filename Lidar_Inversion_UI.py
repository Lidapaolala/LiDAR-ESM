"""Reference UI for layer-averaged optics and joint complete (r,n) outputs.

Requires the NEW Batch_Training_Manager.py, Model_Predictor.py and reference
plot_calipso_inversion_Lidar_layer.py in the same directory. No startup model
loading, training or inversion. Launch the UI explicitly when ready.
"""
import sys
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QComboBox, QLineEdit, QPushButton, QMessageBox, QGroupBox, QFormLayout,
    QFileDialog, QProgressBar, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QScrollArea,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from Model_Predictor import (
    load_observation_context, case_observations, layer_average,
    discover_model_catalog, invert_selected_layer,
)
from plot_calipso_inversion_Lidar_layer import OBSERVATION_CSV


class Worker(QThread):
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, function, *args, parent=None):
        super().__init__(parent)
        self.function, self.args = function, args

    def run(self):
        try:
            self.succeeded.emit(self.function(*self.args))
        except Exception as error:
            self.failed.emit(str(error))


class CaseDialog(QDialog):
    """Choose a case explicitly; do not infer smoke classes from optical values."""
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("添加观测案例")
        form = QFormLayout(self)
        self.name = QLineEdit()
        self.name.setPlaceholderText("例如 Warsaw_2013")
        self.file = QComboBox()
        self.file.addItems(sorted(context["source"]["file"].unique()))
        form.addRow("案例名称", self.name)
        form.addRow("本次过境文件", self.file)
        self.bounds = {}
        for key, title, limits in (("west","经度下限",(-180,180)),
                                    ("east","经度上限",(-180,180)),
                                    ("south","纬度下限",(-90,90)),
                                    ("north","纬度上限",(-90,90)),
                                    ("lower","分析高度下限 km",(-1,40)),
                                    ("upper","分析高度上限 km",(-1,40))):
            field = QDoubleSpinBox()
            field.setRange(*limits)
            field.setDecimals(4)
            self.bounds[key] = field
            form.addRow(title, field)
        self.type_column = QComboBox()
        original = context["original"]
        self.type_column.addItems([c for c in ("Legacy_Type", "Type", "Aerosol_Subtype_ID") if c in original])
        self.types = QLineEdit()
        self.types.setPlaceholderText("填写实际接受的分类值，多个值用英文分号分开")
        self.type_hint = QLabel()
        self.type_hint.setWordWrap(True)
        form.addRow("烟雾分类字段", self.type_column)
        form.addRow("接受的分类值", self.types)
        form.addRow(self.type_hint)
        note = QLabel("高度区间为左闭右开。初始范围取该文件现有廓线范围，请改成论文实际分析区域和烟层。")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.validate_case)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.file.currentIndexChanged.connect(self.populate_bounds)
        self.type_column.currentIndexChanged.connect(self.update_types)
        self.populate_bounds()
        self.update_types()

    def populate_bounds(self):
        data = self.context["source"]
        data = data.loc[data["file"] == self.file.currentText()]
        for key,col,func in (("west","lon","min"),("east","lon","max"),
                             ("south","lat","min"),("north","lat","max"),
                             ("lower","alt","min"),("upper","alt","max")):
            value = getattr(data[col],func)()
            self.bounds[key].setValue(float(value) + (0.0001 if key in {"east","north","upper"} else -0.0001))

    def update_types(self):
        col = self.type_column.currentText()
        values = [] if not col else self.context["original"][col].dropna().astype(str).unique().tolist()
        self.type_hint.setText("现有值：" + "、".join(sorted(v for v in values if v)[:20]))

    def validate_case(self):
        name = self.name.text().strip()
        values = [v.strip() for v in self.types.text().split(";") if v.strip()]
        if not name or not values or not self.type_column.currentText():
            QMessageBox.warning(self,"案例未完整","请填写案例名称和接受的烟雾分类值。")
            return
        col = self.type_column.currentText()
        # Preserve numeric class-column dtype rather than comparing integers to strings.
        dtype = self.context["original"][col].dtype
        try:
            if np.issubdtype(dtype, np.number): values = [float(v) for v in values]
            self.case_definition = {"name":name,"files":[self.file.currentText()],
                "altitude_range_km":[self.bounds["lower"].value(),self.bounds["upper"].value()],
                "lon_lat_bounds":[self.bounds[k].value() for k in ("west","east","south","north")],
                "smoke_type_column":col,"smoke_type_values":values}
            case_observations(self.context,self.case_definition)
        except (ValueError, KeyError) as error:
            QMessageBox.warning(self,"案例无效",str(error))
            return
        self.accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LidAR-ESM 532 nm 粒径分布反演")
        self.resize(1250,850)
        self.context = self.case = self.result = None
        self.catalog, self.events = [], []
        self.worker = None
        self.busy = False
        self.setup_ui()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(510)
        self.controls = QWidget()
        panel = QVBoxLayout(self.controls)
        scroll.setWidget(self.controls)
        layout.addWidget(scroll)

        box = QGroupBox("1 观测数据")
        form = QFormLayout(box)
        self.input_path = QLineEdit(str(OBSERVATION_CSV))
        self.config_path = QLineEdit(str(Path(OBSERVATION_CSV).parent/"Input_Field_Config.json"))
        form.addRow("完整字段CSV",self.path_row(self.input_path,self.browse_csv))
        form.addRow("字段和案例配置",self.path_row(self.config_path,self.browse_config))
        self.load_btn = QPushButton("加载数据并检查质量字段")
        self.load_btn.clicked.connect(self.load_data)
        form.addRow(self.load_btn)
        self.data_info = QLabel("请选择补齐字段的原生廓线文件。")
        self.data_info.setWordWrap(True)
        form.addRow(self.data_info)
        panel.addWidget(box)

        box = QGroupBox("2 观测范围")
        form = QFormLayout(box)
        self.event_combo = QComboBox()
        self.event_combo.currentIndexChanged.connect(self.on_event)
        form.addRow("案例",self.event_combo)
        self.add_case_btn = QPushButton("添加案例范围")
        self.add_case_btn.clicked.connect(self.add_case)
        form.addRow(self.add_case_btn)
        self.overpass_combo = QComboBox()
        self.overpass_combo.currentIndexChanged.connect(self.on_overpass)
        self.layer_combo = QComboBox()
        self.layer_combo.currentIndexChanged.connect(self.on_layer)
        form.addRow("过境",self.overpass_combo)
        form.addRow("高度区间 km",self.layer_combo)
        self.layer_info = QLabel("同一次过境、每0.1 km层先平均光学系数。")
        self.layer_info.setWordWrap(True)
        form.addRow(self.layer_info)
        panel.addWidget(box)

        box = QGroupBox("3 模型")
        form = QFormLayout(box)
        self.model_root = QLineEdit(str(Path(__file__).resolve().parent/"Reference_WholePSD_Results"))
        form.addRow("新模型运行目录",self.path_row(self.model_root,self.browse_models))
        self.scan_btn = QPushButton("读取新模型目录")
        self.scan_btn.clicked.connect(self.scan_models)
        form.addRow(self.scan_btn)
        self.mix_combo, self.scenario_combo = QComboBox(), QComboBox()
        self.mix_combo.currentIndexChanged.connect(self.on_mix)
        self.scenario_combo.currentIndexChanged.connect(self.invalidate_result)
        form.addRow("BC:OC:硫酸盐数量比",self.mix_combo)
        form.addRow("训练情景",self.scenario_combo)
        self.model_info = QLabel("湿度模型由所选层的平均RH自动选择；缺少对应模型时停止。")
        self.model_info.setWordWrap(True)
        form.addRow(self.model_info)
        panel.addWidget(box)

        self.run_btn = QPushButton("反演所选高度层")
        self.run_btn.clicked.connect(self.run_inversion)
        panel.addWidget(self.run_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0,1)
        self.progress.setValue(0)
        panel.addWidget(self.progress)
        self.status = QLabel("等待加载数据。")
        self.status.setWordWrap(True)
        panel.addWidget(self.status)
        self.results_label = QLabel("rg：—\nσg：—\n有效半径：—")
        self.results_label.setWordWrap(True)
        panel.addWidget(self.results_label)
        self.grid_label = QLabel("一对平均光学量一次输出整组配对的半径和分布值，再单独拟合粒径参数。")
        self.grid_label.setWordWrap(True)
        panel.addWidget(self.grid_label)
        self.save_btn = QPushButton("导出曲线、参数和来源")
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setEnabled(False)
        panel.addWidget(self.save_btn)
        panel.addStretch()
        self.figure = Figure(figsize=(7,5),dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        layout.addWidget(self.canvas,1)
        self.reset_plot()
        self.input_path.textChanged.connect(self.invalidate_data)
        self.config_path.textChanged.connect(self.invalidate_data)
        self.model_root.textChanged.connect(self.invalidate_catalog)

    def path_row(self, field, callback):
        widget=QWidget()
        row=QHBoxLayout(widget)
        row.setContentsMargins(0,0,0,0)
        row.addWidget(field)
        button=QPushButton("浏览")
        button.clicked.connect(callback)
        row.addWidget(button)
        return widget

    def browse_csv(self):
        path,_=QFileDialog.getOpenFileName(self,"选择原生观测CSV",str(Path(self.input_path.text()).parent),
            "CSV (*.csv *.csv.gz);;All files (*)")
        if path:self.input_path.setText(path)

    def browse_config(self):
        path,_=QFileDialog.getOpenFileName(self,"选择字段配置",str(Path(self.config_path.text()).parent),"JSON (*.json)")
        if path:self.config_path.setText(path)

    def browse_models(self):
        path=QFileDialog.getExistingDirectory(self,"选择新模型的具体运行目录",self.model_root.text())
        if path:self.model_root.setText(path)

    def invalidate_result(self,*_):
        self.result=None
        self.save_btn.setEnabled(False)
        self.results_label.setText("rg：—\nσg：—\n有效半径：—")
        self.grid_label.setText("一对平均光学量一次输出整组配对的半径和分布值，再单独拟合粒径参数。")
        self.reset_plot()

    def invalidate_data(self,*_):
        self.context=self.case=None
        self.events=[]
        self.event_combo.clear()
        self.overpass_combo.clear()
        self.layer_combo.clear()
        self.data_info.setText("数据或配置路径已改变，请重新加载。")
        self.layer_info.setText("请加载数据并选择案例、过境和高度层。")
        self.invalidate_catalog()
        self.invalidate_result()

    def invalidate_catalog(self,*_):
        self.catalog=[]
        self.mix_combo.clear()
        self.scenario_combo.clear()
        self.model_info.setText("模型目录已改变，请重新读取。")
        self.invalidate_result()

    def start_job(self, function, args, callback, message):
        if self.busy:return
        self.busy=True
        self.controls.setEnabled(False)
        self.status.setText(message)
        self.progress.setRange(0,0)
        worker=Worker(function,*args,parent=self)
        self.worker=worker
        worker.succeeded.connect(callback)
        worker.failed.connect(self.job_error)
        worker.finished.connect(self.job_finished)
        worker.start()

    def job_error(self,message):
        self.status.setText("处理失败："+message)
        QMessageBox.warning(self,"无法完成",message)

    def job_finished(self):
        self.busy=False
        self.controls.setEnabled(True)
        self.progress.setRange(0,1)
        self.progress.setValue(1)
        worker=self.worker
        self.worker=None
        if worker is not None:worker.deleteLater()

    def load_data(self):
        self.invalidate_data()
        self.start_job(load_observation_context,(self.input_path.text(),self.config_path.text()),
                       self.data_loaded,"正在读取原生廓线和检查质量字段…")

    def data_loaded(self,context):
        self.context=context
        self.data_info.setText(f"原生距离箱：{len(context['source']):,}；通过当前光学、位置和RH检查：{int(context['valid'].sum()):,}。")
        self.events=list(context["config"].get("events",[]))
        self.refresh_cases()
        registry=context["config"].get("model_registry",{})
        if registry:
            entries,errors=discover_model_catalog(registry=registry)
            self.set_catalog(entries,errors)
        self.status.setText("数据已加载。请选择案例；配置没有案例时可点击“添加案例范围”。")

    def refresh_cases(self):
        self.event_combo.clear()
        self.event_combo.addItems([event.get("name","未命名案例") for event in self.events])
        self.on_event()

    def add_case(self):
        if self.context is None:
            QMessageBox.information(self,"先加载数据","请先加载原生廓线及字段配置。")
            return
        dialog=CaseDialog(self.context,self)
        if dialog.exec_()==QDialog.Accepted:
            self.events.append(dialog.case_definition)
            self.refresh_cases()
            self.event_combo.setCurrentIndex(len(self.events)-1)

    def on_event(self,*_):
        self.case=None
        self.invalidate_result()
        self.overpass_combo.clear()
        self.layer_combo.clear()
        index=self.event_combo.currentIndex()
        if self.context is None or index<0:return
        try:
            self.case=case_observations(self.context,self.events[index])
            self.overpass_combo.addItems(sorted(self.case["overpass"].unique()))
        except (ValueError,KeyError) as error:
            self.layer_info.setText(str(error))

    def on_overpass(self,*_):
        self.invalidate_result()
        self.layer_combo.clear()
        if self.case is None:return
        part=self.case.loc[self.case["overpass"]==self.overpass_combo.currentText()]
        for index,group in part.groupby("bin_index",sort=True):
            count=int(self.context["valid"].loc[group.index].sum())
            self.layer_combo.addItem(f"[{index*.1:.1f}, {(index+1)*.1:.1f}) — 有效{count}条",int(index))
        self.on_layer()

    def on_layer(self,*_):
        self.invalidate_result()
        if self.context is None or self.case is None or self.layer_combo.currentIndex()<0:return
        try:
            means,_,_=layer_average(self.context,self.case,self.overpass_combo.currentText(),self.layer_combo.currentData())
            self.layer_info.setText(f"消光均值：{means['alpha_532']:.6g} km⁻¹\n后向散射均值：{means['beta_532']:.6g} km⁻¹ sr⁻¹\nRH均值：{means['RH_mean_percent']:.2f}% → RH模型：{means['RH_model_percent']:g}%\n有效光学对：{means['n_valid_pairs']}（不等于独立廓线数）")
        except (ValueError,KeyError) as error:self.layer_info.setText(str(error))

    def scan_models(self):
        self.invalidate_catalog()
        self.start_job(discover_model_catalog,(self.model_root.text(),None),
                       lambda result:self.set_catalog(*result),"正在读取新模型元数据…")

    def set_catalog(self,entries,errors):
        self.catalog=entries
        self.mix_combo.clear()
        self.mix_combo.addItems(sorted({entry['mixing_ratio'] for entry in entries}))
        self.model_info.setText(f"可用新模型：{len(entries)}个。RH按层自动选择。" if entries else
            "没有找到新结构模型。请先完成新版训练，不能加载旧双输出模型。")
        self.status.setText("模型目录已读取。" + (f"有{len(errors)}个无效条目：{errors[0]}" if errors else ""))
        self.on_mix()

    def on_mix(self,*_):
        self.invalidate_result()
        self.scenario_combo.clear()
        ratio=self.mix_combo.currentText()
        scenarios=sorted({entry['scenario_key'] for entry in self.catalog if entry['mixing_ratio']==ratio})
        self.scenario_combo.addItems(scenarios)

    def run_inversion(self):
        self.invalidate_result()
        if self.context is None or self.case is None or self.layer_combo.currentIndex()<0:
            QMessageBox.warning(self,"未就绪","请先加载数据并选择案例、过境和高度层。")
            return
        if not self.catalog or not self.mix_combo.currentText() or not self.scenario_combo.currentText():
            QMessageBox.warning(self,"模型未就绪","请读取新结构模型的具体运行目录。")
            return
        event=self.events[self.event_combo.currentIndex()]
        args=(self.context,event,self.overpass_combo.currentText(),self.layer_combo.currentData(),
              self.mix_combo.currentText(),self.scenario_combo.currentText(),self.catalog)
        self.start_job(invert_selected_layer,args,self.result_ready,"正在反演该层完整PSD…")

    def result_ready(self,result):
        self.result=result
        curve,diag=result['curve'],result['diagnostics']
        self.reset_plot()
        self.ax.scatter(curve.radius_um,curve.predicted_dN_dr_cm3_um,s=22,label="Jointly predicted (r, n) nodes")
        if diag['fit_status']=='success':
            grid=np.geomspace(curve.radius_um.min(),curve.radius_um.max(),200)
            N,rg,sg=diag['N0_fitted_full_lognormal_cm3'],diag['rg_um'],diag['sigma_g']
            density=N/(grid*np.sqrt(2*np.pi)*np.log(sg))*np.exp(-.5*(np.log(grid/rg)/np.log(sg))**2)
            self.ax.plot(grid,density,color='crimson',label="Separate lognormal fit")
            self.results_label.setText(f"rg：{rg:.5g} μm\nσg：{sg:.5g}\n原始PSD有限范围有效半径：{diag['reff_raw_finite_range_um']:.5g} μm\n拟合完整分布有效半径：{diag['reff_fitted_full_lognormal_um']:.5g} μm")
            self.status.setText("所选层反演完成。原始预测与拟合分别保存。")
        else:
            self.results_label.setText("已预测PSD；对数正态拟合失败，参数留空。")
            self.status.setText(diag.get('fit_reason','拟合失败'))
        layer=diag['layer']
        self.ax.set_title(f"PSD [{layer['bin_lower_km']:.1f}, {layer['bin_upper_km']:.1f}) km")
        self.ax.set_xlim(curve.radius_um.min()*.98,curve.radius_um.max()*1.02)
        self.ax.legend()
        self.figure.tight_layout()
        self.canvas.draw()
        note = f"模型直接输出 {diag['node_count']} 对(r,n)；半径范围 {diag['radius_min_um']:.4g}–{diag['radius_max_um']:.4g} μm。"
        if diag['paired_nodes_reordered']:
            note += " 已按预测半径排序，配对的分布值同步移动。"
        if diag['outside_training_optical_box']:
            note += " 当前平均光学量超出该模型训练输入范围。"
        self.grid_label.setText(note)
        self.save_btn.setEnabled(True)

    def reset_plot(self):
        self.ax.clear()
        self.ax.set_title("Particle Size Distribution")
        self.ax.set_xlabel(r"Predicted particle radius r ($\mu$m)")
        self.ax.set_ylabel(r"dN/dr (cm$^{-3}$ $\mu$m$^{-1}$)")
        self.ax.set_xscale('log')
        self.ax.grid(True,alpha=.3,which='both')
        self.canvas.draw_idle()

    def save_result(self):
        if self.result is None:return
        chosen=QFileDialog.getExistingDirectory(self,"选择导出位置")
        if not chosen:return
        folder=Path(chosen)/("LidAR_ESM_layer_"+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        try:
            folder.mkdir(exist_ok=False)
            self.result['curve'].to_csv(folder/'PSD.csv',index=False)
            self.result['provenance'].to_csv(folder/'Input_Provenance.csv',index=False)
            self.result['quality_audit'].to_csv(folder/'Selected_Layer_Quality_Audit.csv',index=False)
            (folder/'Diagnostics.json').write_text(json.dumps(self.result['diagnostics'],ensure_ascii=False,indent=2),encoding='utf-8')
            self.figure.savefig(folder/'PSD.png',dpi=300)
            self.status.setText("结果已导出到："+str(folder))
        except (OSError,ValueError) as error:QMessageBox.warning(self,"导出失败",str(error))

    def closeEvent(self,event):
        if self.busy:
            QMessageBox.information(self,"正在处理","请等待当前数据读取或反演结束后再关闭。")
            event.ignore()
        else:event.accept()


if __name__=='__main__':
    application=QApplication(sys.argv)
    application.setStyle('Fusion')
    window=MainWindow()
    window.show()
    sys.exit(application.exec_())
