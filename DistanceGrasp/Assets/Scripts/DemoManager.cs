using Assets.Oculus.VR.Editor;
using Oculus.Interaction.DebugTree;
using Oculus.Interaction.HandGrab;
using System;
using System.IO;
using System.Collections.Generic;
using System.Collections;
using TMPro;
using UnityEngine;
using System.Linq;
using UnityEngine.UI;
using Oculus.Interaction;
using Oculus.Interaction.Input;
using Oculus.VR;

[DefaultExecutionOrder(25)]
public class DemoManager : MonoBehaviour
{
    [HideInInspector]
    public GameObject[] Objects;
    public DistanceHandGrabInteractor interactor;

    public string UserName;
    public GameObject CounterUI;
    private TextMeshProUGUI CounterText;
    public AudioSource audioSource;
    
    // 自由选择模式相关
    private Dictionary<GameObject, (Vector3 position, Quaternion rotation)> initialTransforms = new Dictionary<GameObject, (Vector3, Quaternion)>();
    private string SelectedObjectName;
    private int WrongGraspCount;
    
    private UserStudyDataRecorder dataRecorder;
    private int currentPacketId = 0;
    
    // TrackData引用
    private TrackData trackData;

    [Header("Prefab Folder Selection")]
    [SerializeField] public string prefabFolderName;  // 从指定文件夹选择物体
    
    // Session引用
    private Session session;
    
    [Header("Free Selection Settings")]
    [SerializeField] private bool autoResetAfterSelection = true;  // 选择后自动重置到原始位置
    [SerializeField] private float resetDelay = 1.0f;  // 重置延迟时间（秒）
    
    // 自由选择模式统计
    private int totalSelections = 0;
    private Dictionary<string, int> selectionCount = new Dictionary<string, int>();
    
    [Header("Object Placement Consistency")]
    [SerializeField] private bool ensurePlacementConsistency = true;  // 确保物体摆放位置一致
    
    [Header("Session Type Selection")]
    [SerializeField] public char selectedSessionType;  // 选中的SessionType (P/G/C)
    

    #region Unity Lifecycle

    private void Awake()
    {
        if (!this.enabled)
        {
            this.enabled = true;
        }
        InitializeComponents();
        InitializeDataRecorder();
        InitializeTrackData();
        InitializeSession();
        InitializeFreeSelectionMode();
        
        // 物体生成将在Start()中进行，避免重复生成
    }

    private IEnumerator Start()
    {   
        Debug.Log("Starting free selection mode - users can select any object freely");
        
        // 确保物体已生成
        if (ensurePlacementConsistency)
        {
            GenerateAndPlaceObjects();
        }
        
        // 初始化数据记录
        InitializeDataRecording();
        
        // 更新UI显示
        UpdateSelectionStatsUI();
        
        yield return null;
    }

    void Update()
    {   
        // 处理空格键选择/取消选择
        if (Input.GetKeyDown(KeyCode.Space))
        {
            Debug.Log($"Space key pressed! Interactable: {interactor.Interactable?.GetObjName() ?? "null"}");
            Debug.Log($"useSpaceKeyForSelection: {interactor.useSpaceKeyForSelection}");
            Debug.Log($"SelectedInteractable: {interactor.SelectedInteractable?.GetObjName() ?? "null"}");
            
            // The actual space key handling is now done in DistanceHandGrabInteractor
            // This is just for debugging/logging purposes
        }
    }

    private void OnDestroy()
    {
        // 取消订阅事件
        TrackData.OnTelemetryDataSent -= OnTelemetryDataSent;
    }

    #endregion

    #region Initialization Methods

    private void InitializeComponents()
    {
        interactor.UserID = UserName;
        interactor.OnSelectTrue += HandleSelectTrue;
        interactor.OnSelectFalse += HandleSelectFalse;
        interactor.OnSelectEnd += HandleSelectEnd;
        interactor.OnSelectInterrupt += HandleSelectInterrupt;

        CounterText = CounterUI.GetComponentInChildren<TextMeshProUGUI>();
    }

    private void InitializeDataRecorder()
    {
        dataRecorder = UserStudyDataRecorder.Instance;
        TrackData.OnTelemetryDataSent += OnTelemetryDataSent;
    }

    private void InitializeTrackData()
    {
        trackData = FindObjectOfType<TrackData>();
    }

    private void InitializeSession()
    {
        session = FindObjectOfType<Session>();
        if (session == null)
        {
            Debug.LogError("No Session component found in scene! Please add a Session component.");
            return;
        }
        
        // 设置Session的prefabFolderName
        session.prefabFolderName = prefabFolderName;
        // 设置使用原始位置摆放
        session.useOriginalPositions = true;

        PlayerPrefs.SetString("SessionType", selectedSessionType.ToString());
        PlayerPrefs.Save();
        SetConfig();
    }

    private void InitializeFreeSelectionMode()
    {
        Debug.Log($"Using prefab folder: {prefabFolderName}");
        Debug.Log($"ensurePlacementConsistency: {ensurePlacementConsistency}");
        
        // 重置统计信息
        totalSelections = 0;
        selectionCount.Clear();
    }

    private void InitializeDataRecording()
    {
        string sessionName = $"{prefabFolderName}_{selectedSessionType}";
        dataRecorder.InitializeExperiment(UserName, selectedSessionType.ToString(), 0, prefabFolderName, sessionName);
        dataRecorder.RecordObjectInitialization(Objects);
        dataRecorder.ClearTrialData();
    }

    #endregion

    #region SessionType Selection
    
    /// <summary>
    /// 设置DistanceHandGrabInteractor的配置
    /// </summary>
    public void SetConfig()
    {
        ExpConfig config = Session.GetExpConfig(selectedSessionType);
        interactor.MethodID = config.MethodID;
        interactor.useSpaceKeyForSelection = true; //
        
       
        // 创建一个虚拟的Target
        var virtualTarget = new DistanceHandGrabInteractable();
        virtualTarget.ObjID = 999; // 使用特殊的ObjID
        
        // 设置所有物体的ObjID为相同的值
        if (Objects != null)
        {
            foreach (var obj in Objects)
            {
                var interactable = obj.GetComponent<DistanceHandGrabInteractable>();
                if (interactable != null)
                {
                    interactable.ObjID = 999; // 让所有物体都匹配Target
                }
            }
        }
        
        interactor.Target = virtualTarget;
        Debug.Log("Set virtual Target for free selection mode");
        
        
        Debug.Log($"Set interactor.MethodID to {config.MethodID} for SessionType {selectedSessionType}");
    }
    


    #endregion

    #region Object Generation and Management
    
    /// <summary>
    /// 生成并摆放物体（统一入口）
    /// </summary>
    private void GenerateAndPlaceObjects()
    {
        if (!ensurePlacementConsistency)
        {
            Debug.Log("Placement consistency is disabled. Skipping object generation.");
            return;
        }
        
        if (session == null)
        {
            Debug.LogError("Session is not initialized! Cannot generate objects.");
            return;
        }

        // 使用Session重新生成物体
        session.RegenerateObjects();
        
        // 获取Session生成的物体
        Objects = session.Objects;
        
        // 更新initialTransforms
        initialTransforms.Clear();
        if (Objects != null)
        {
            for (int i = 0; i < Objects.Length; i++)
            {
                if (Objects[i] != null)
                {
                    initialTransforms[Objects[i]] = (Objects[i].transform.position, Objects[i].transform.rotation);
                }
            }
        }
        
        // 设置TrackData的Objects数组
        if (trackData != null)
        {
            trackData.Objects = Objects;
            Debug.Log($"Updated TrackData Objects: {Objects?.Length ?? 0} objects");
        }
        
        Debug.Log($"Generated {Objects?.Length ?? 0} objects using Session from {prefabFolderName}");
    }
    
    
    /// <summary>
    /// 重置所有物体到原始位置
    /// </summary>
    public void ResetObjects()
    {
        foreach (var obj in initialTransforms.Keys)
        {
            if (obj != null)
            {
                obj.transform.position = initialTransforms[obj].position;
                obj.transform.rotation = initialTransforms[obj].rotation;
            }
        }
    }

    #endregion

    #region Selection Handling

    public void HandleSelectTrue(object sender, EventArgs e)
    {   
        Debug.Log("=== HandleSelectTrue called ===");
        
        // 获取被选择对象的名称
        if (interactor.SelectedInteractable != null)
        {
            SelectedObjectName = interactor.SelectedInteractable.GetObjName();
            Debug.Log($"SelectedInteractable: {SelectedObjectName}");
            Debug.Log($"SelectedInteractable position: {interactor.SelectedInteractable.transform.position}");
            Debug.Log($"Interactor State: {interactor.State}");
            Debug.Log($"useSpaceKeyForSelection: {interactor.useSpaceKeyForSelection}");
        }
        else
        {
            Debug.Log("SelectedInteractable is null!");
        }
        
        Debug.Log($"Object selected: {SelectedObjectName}");
        
        // 更新统计信息
        UpdateSelectionStats(SelectedObjectName);
        
        // 记录抓取结果
        // RecordGraspResult();
        
        
    }

    public void HandleSelectFalse(object sender, EventArgs e)
    {   
        // 获取被选择对象的名称
        if (interactor.SelectedInteractable != null)
        {
            SelectedObjectName = interactor.SelectedInteractable.GetObjName();
        }
        
        // 记录错误选择
        WrongGraspCount++;
        Debug.Log($"Wrong object selected: {SelectedObjectName}");
    }

    public void HandleSelectEnd(object sender, EventArgs e)
    {   
        Debug.Log("=== HandleSelectEnd called ===");
        Debug.Log("Object was unselected - resetting to original position");
        
        // 重置物体到原始位置
        ResetObjects();
    }

    public void HandleSelectInterrupt(object sender, EventArgs e)
    {
        // 处理选择中断
    }
    
    /// <summary>
    /// 更新选择统计信息
    /// </summary>
    private void UpdateSelectionStats(string objectName)
    {
        totalSelections++;
        if (selectionCount.ContainsKey(objectName))
        {
            selectionCount[objectName]++;
                }
                else
                {
            selectionCount[objectName] = 1;
        }
        
        UpdateSelectionStatsUI();
    }

    /// <summary>
    /// 记录抓取结果
    /// </summary>
    private void RecordGraspResult()
    {
        if (currentPacketId > 0)
        {
            // 简化的抓取结果记录，不包含分数信息
            dataRecorder.RecordGraspResult(0, currentPacketId, SelectedObjectName, "success", 
                0.0f, WrongGraspCount, new Dictionary<string, float>(), new Dictionary<string, float>(), new Dictionary<string, float>());
        }
    }

    /// <summary>
    /// 延迟重置选中的物体到原始位置
    /// </summary>
    private IEnumerator ResetSelectedObjectAfterDelay()
    {
        yield return new WaitForSeconds(resetDelay);
        ResetObjects();
        Debug.Log("Objects reset to original positions after selection");
    }

    #endregion

    #region UI Management

    /// <summary>
    /// 更新选择统计信息的UI显示
    /// </summary>
    private void UpdateSelectionStatsUI()
    {
        if (CounterText != null)
        {
            string statsText = $"Free Selection Mode\nPrefab Folder: {prefabFolderName}\nTotal Selections: {totalSelections}\n";
            
            // 显示每个物体的选择次数
            foreach (var kvp in selectionCount)
            {
                statsText += $"{kvp.Key}: {kvp.Value} times\n";
            }
            
            CounterText.text = statsText;
            CounterText.color = Color.green;
        }
    }

    #endregion


    #region Data Recording

    private void OnTelemetryDataSent(int packetId)
    {
        currentPacketId = packetId;
        Debug.Log($"Received packetId: {packetId}");
    }


    #endregion

    #region Public Methods

    public void WrongGrasp()
    {
        WrongGraspCount++;
    }
    
    public void Quit()
    {   
        // 保存实验数据
        if (UserStudyDataRecorder.Instance != null)
        {
            UserStudyDataRecorder.Instance.SaveDataToFiles();
        }
        
        Debug.Log($"Free Selection Mode completed. Total selections: {totalSelections}");
        
        #if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
        #else
        Application.Quit();
        #endif
    }

    #endregion
}