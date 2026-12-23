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

[DefaultExecutionOrder(100)]
public class SimpleTestManager : MonoBehaviour
{
    [HideInInspector]
    public GameObject[] Objects;
    public DistanceHandGrabInteractor interactor;
    [Header("Expand Selection Technique")]
    [SerializeField] private ExpandSelectionController expandSelectionController;
    public Material glowMaterial;
    public GameObject progressBarPrefab;
    public GameObject posProgressBarPrefab;
    public GameObject gesProgressBarPrefab;
    private List<Slider> progressBars = new List<Slider>();
    private List<Slider> posProgressBars = new List<Slider>();
    private List<Slider> gesProgressBars = new List<Slider>();
    public Material originalMaterial;
    public int timeLimit;

    [HideInInspector]
    public DistanceHandGrabInteractable Target;

    public string UserName;

    [Tooltip("For Each Character's meaning, check line 13-16 in Session.cs")]
    public string SessionTypes = "PC";
    private int SessionTypeIndex = 0;
    private int SessionTypeCount;
    private char SessionType;
    public bool IsExpandSession => SessionType == 'E';
    public bool IsCountingDown => isCountingDown;
    public bool IsWaitingForSessionTransition => waitingForSessionTransition;
    public bool IsWaitingForXButton => waitingForXButton;
    public GameObject CounterUI;
    private TextMeshProUGUI CounterText;
    public GameObject ScoreUI;
    public GameObject PosScoreUI;
    public GameObject GesScoreUI;
    public TextMeshProUGUI ScoreText;
    public TextMeshProUGUI posScoreText;
    public TextMeshProUGUI gesScoreText;
    [HideInInspector]
    private int TrialIndex;
    private BlockDataPackage BlockData;
    private Dictionary<GameObject, (Vector3 position, Quaternion rotation)> initialTransforms = new Dictionary<GameObject, (Vector3, Quaternion)>();
    private int WrongGraspCount;
    private string TargetObjectName;
    private string SelectedObjectName;
    private System.DateTime GraspingStartTime;
    private System.DateTime GraspingLimitedTime;
    private System.DateTime GraspingEndTime;
    public AudioSource audioSource;
    private bool isCountingDown = false;
    
    private bool waitingForXButton = false;
    private bool waitingForSessionTransition = false;
    
    private UserStudyDataRecorder dataRecorder;
    private int currentPacketId = 0;
    
    // TrackData引用
    private TrackData trackData;

    // 新增：实验分组系统
    [Header("Experiment Grouping System")]
    [SerializeField] private bool useGroupedExperiment = true;
    [SerializeField] private bool showExperimentProgress = true;
    
    [Header("Group Selection")]
    [SerializeField] private string selectedLowGroup = "low_X";  // 从low_X和low_Y中选择
    [SerializeField] private string selectedHighGroup = "high_X"; // 从high_X和high_Y中选择
    
    [Header("Object Placement Consistency")]
    [SerializeField] private bool ensurePlacementConsistency = true;  // 确保物体摆放位置一致
    [SerializeField] private bool useSeedBasedPlacement = true;      // 使用种子基础的摆放
    [SerializeField] private int placementSeed = 12345;             // 摆放种子值
    
    // 实验组定义
    private Dictionary<string, List<string>> experimentGroups;
    private List<ExperimentSession> allSessions;
    private int currentSessionIndex = 0;
    

    // 实验会话数据结构
    [System.Serializable]
    public class ExperimentSession
    {
        public string sceneName;
        public float angleStep;
        public string groupName;
        public bool isCompleted;
        
        public ExperimentSession(string scene, float angle, string group)
        {
            sceneName = scene;
            angleStep = angle;
            groupName = group;
            isCompleted = false;
        }
        
        public override string ToString()
        {
            return $"{groupName}_{sceneName}_angle{angleStep}";
        }
    }

    private void Awake()
    {
        SessionTypeCount = SessionTypes.Length;

        interactor.UserID = UserName;
        interactor.OnSelectTrue += HandleSelectTrue;
        interactor.OnSelectFalse += HandleSelectFalse;
        interactor.OnSelectEnd += HandleSelectEnd;
        interactor.OnSelectInterrupt += HandleSelectInterrupt;

        CounterText = CounterUI.GetComponentInChildren<TextMeshProUGUI>();
        ScoreText = ScoreUI.GetComponentInChildren<TextMeshProUGUI>();
        posScoreText = PosScoreUI.GetComponentInChildren<TextMeshProUGUI>();
        gesScoreText = GesScoreUI.GetComponentInChildren<TextMeshProUGUI>();

        dataRecorder = UserStudyDataRecorder.Instance;
        
        // 获取TrackData引用
        trackData = FindObjectOfType<TrackData>();
    
        TrackData.OnTelemetryDataSent += OnTelemetryDataSent;
        
        // 初始化实验分组系统
        if (useGroupedExperiment)
        {
            InitializeExperimentGroups();
            
            // 检查实验进度，从未完成的地方开始
            CheckAndResumeExperimentProgress();
        }

        if (expandSelectionController != null)
        {
            expandSelectionController.Initialize(this, interactor);
        }
    }
    
    /// <summary>
    /// 初始化实验分组系统
    /// </summary>
    private void InitializeExperimentGroups()
    {
        // 定义所有可用的实验组
        Dictionary<string, List<string>> allGroups = new Dictionary<string, List<string>>
        {
            { "low_X", new List<string> { "Scene1_1", "Scene1_3", "Scene1_5", "Scene1_7" } }, 
            { "low_Y", new List<string> { "Scene1_2", "Scene1_4", "Scene1_6", "Scene1_8"  } }, 
            { "high_X", new List<string> { "Scene2_1", "Scene2_3", "Scene2_5", "Scene2_7" } }, 
            { "high_Y", new List<string> { "Scene2_2", "Scene2_4", "Scene2_6", "Scene2_8" } }
            //  { "low_X", new List<string> { "test", "test", "test", "test" } }, 
            // { "low_Y", new List<string> { "test", "test", "test", "test"  } }, 
            // { "high_X", new List<string> { "test", "test", "test", "test" } }, 
            // { "high_Y", new List<string> { "test", "test", "test", "test" } }
        };
        
        // 只使用选定的组
        experimentGroups = new Dictionary<string, List<string>>
        {
            { selectedLowGroup, allGroups[selectedLowGroup] },
            { selectedHighGroup, allGroups[selectedHighGroup] }
        };
        
        Debug.Log($"Selected groups: {selectedLowGroup} and {selectedHighGroup}");
        
        // 生成所有实验会话
        GenerateAllSessions();
    }
    
    /// <summary>
    /// 生成所有实验会话
    /// </summary>
    private void GenerateAllSessions()
    {
        allSessions = new List<ExperimentSession>();
        
        // 获取选定的组
        List<string> lowGroupScenes = experimentGroups[selectedLowGroup];
        List<string> highGroupScenes = experimentGroups[selectedHighGroup];
        
        // 前8个sessions: 选定的low组的所有场景，先angle1.0，再angle5.0
        foreach (string scene in lowGroupScenes)
        {
            // 先添加angle1.0
            ExperimentSession session1 = new ExperimentSession(scene, 1.0f, selectedLowGroup);
            allSessions.Add(session1);
        }
        
        foreach (string scene in lowGroupScenes)
        {
            // 再添加angle5.0
            ExperimentSession session5 = new ExperimentSession(scene, 5.0f, selectedLowGroup);
            allSessions.Add(session5);
        }
        
        // 后8个sessions: 选定的high组的所有场景，先angle1.0，再angle5.0
        foreach (string scene in highGroupScenes)
        {
            // 先添加angle1.0
            ExperimentSession session1 = new ExperimentSession(scene, 1.0f, selectedHighGroup);
            allSessions.Add(session1);
        }
        
        foreach (string scene in highGroupScenes)
        {
            // 再添加angle5.0
            ExperimentSession session5 = new ExperimentSession(scene, 5.0f, selectedHighGroup);
            allSessions.Add(session5);
        }
        
        Debug.Log($"Generated {allSessions.Count} sessions with selected groups: {selectedLowGroup} and {selectedHighGroup}");
        
        // 随机打乱会话顺序（可选）
        // ShuffleSessions();
    }

    /// <summary>
    /// 检查实验进度，从未完成的地方开始
    /// </summary>
    private void CheckAndResumeExperimentProgress()
    {
        if (!useGroupedExperiment || allSessions == null) return;        
        
        // 过滤已完成的sessions，只保留未完成的
        FilterCompletedSessions();

        
        if (allSessions.Count == 0)
        {
            // 所有sessions都完成了
            Debug.Log("\n=== ALL EXPERIMENTS COMPLETED ===");
            Debug.Log("Quitting application...");
            Quit();
            return;
        }
        
    }

    /// <summary>
    /// 过滤已完成的sessions，只保留未完成的sessions
    /// </summary>
    private void FilterCompletedSessions()
    {
        List<ExperimentSession> remainingSessions = new List<ExperimentSession>();
        int totalSessions = allSessions.Count;
        int completedSessions = 0;

        Debug.Log($"\n=== FILTERING COMPLETED SESSIONS ===");

        // 检查每个Session Type的完成状态
        for (int sessionType = 0; sessionType < SessionTypeCount; sessionType++)
        {
            Debug.Log($"\n--- Checking Session Type {sessionType + 1}: {SessionTypes[sessionType]} ---");

            // 检查当前Session Type下的所有sessions
            for (int sessionIndex = 0; sessionIndex < allSessions.Count; sessionIndex++)
            {
                string sessionName = $"{allSessions[sessionIndex].groupName}_{allSessions[sessionIndex].sceneName}_angle{allSessions[sessionIndex].angleStep:F1}";
                string sessionTypeName = SessionTypes[sessionType].ToString();

                // 检查对应的数据文件夹和ExperimentInfo.json文件是否存在
                string dataPath = $"../user_study_data/{UserName}/{sessionName}/{sessionTypeName}";
                string experimentInfoPath = System.IO.Path.Combine(dataPath, "ExperimentInfo.json");
                bool experimentInfoExists = System.IO.File.Exists(experimentInfoPath);

                if (!experimentInfoExists)
                {
                    // 这个session未完成，保留在列表中
                    remainingSessions.Add(allSessions[sessionIndex]);
                    Debug.Log($"Keeping session: {allSessions[sessionIndex]}");

                    string recordContinualDataPath = System.IO.Path.Combine(dataPath, "record_continual_data");
                    bool recordedDataCollectionExists = System.IO.Directory.Exists(recordContinualDataPath);
                    if (recordedDataCollectionExists)
                    {
                        System.IO.Directory.Delete(recordContinualDataPath, true);
                        Debug.Log($"Deleted existing recorded_data_collection folder: {recordContinualDataPath}");
                    }
                }
                else
                {
                    completedSessions++;
                    Debug.Log($"Completed session: {allSessions[sessionIndex]}");
                }
            }
        }

        // 更新allSessions列表，只保留未完成的sessions
        allSessions = remainingSessions;

        Debug.Log($"\n=== SESSION COMPLETION SUMMARY ===");
        Debug.Log($"Remaining Sessions: {allSessions.Count}");
        for (int i = 0; i < allSessions.Count; i++)
        {
            Debug.Log($"Remaining Session {i + 1}: {allSessions[i]}");
        }
    }
    
    /// <summary>
    /// 随机打乱会话顺序
    /// </summary>
    private void ShuffleSessions()
    {
        System.Random rng = new System.Random();
        int n = allSessions.Count;
        while (n > 1)
        {
            n--;
            int k = rng.Next(n + 1);
            ExperimentSession value = allSessions[k];
            allSessions[k] = allSessions[n];
            allSessions[n] = value;
        }
    }
    
    /// <summary>
    /// 获取当前实验会话
    /// </summary>
    public ExperimentSession GetCurrentSession()
    {
        if (allSessions != null && currentSessionIndex < allSessions.Count)
        {
            return allSessions[currentSessionIndex];
        }
        return null;
    }
    
    /// <summary>
    /// 完成当前会话
    /// </summary>
    public void CompleteCurrentSession()
    {
        if (allSessions != null && currentSessionIndex < allSessions.Count)
        {
            allSessions[currentSessionIndex].isCompleted = true;
            waitingForXButton = true;
            Debug.Log($"Completed session: {allSessions[currentSessionIndex]}");
        }
    }
    
    /// <summary>
    /// 移动到下一个会话
    /// </summary>
    public bool MoveToNextSession()
    {
        if (allSessions == null) return false;
        
        currentSessionIndex++;
        if (currentSessionIndex >= allSessions.Count)
        {
            Debug.Log("All sessions completed!");
            return false;
        }
        
        Debug.Log($"Moving to session {currentSessionIndex + 1}: {allSessions[currentSessionIndex]}");
        return true;
    }
    
    /// <summary>
    /// 重置实验进度
    /// </summary>
    public void ResetExperimentProgress()
    {
        currentSessionIndex = 0;
        if (allSessions != null)
        {
            foreach (var session in allSessions)
            {
                session.isCompleted = false;
            }
        }
        Debug.Log("Experiment progress reset");
    }
        
        
    /// <summary>
    /// 生成一致的物体摆放位置
    /// </summary>
    /// <param name="sceneName">场景名称</param>
    /// <param name="angleStep">角度步长</param>
    /// <returns>物体摆放位置字典</returns>
    public Dictionary<GameObject, (Vector3 position, Quaternion rotation)> GenerateConsistentPlacement(string sceneName, float angleStep)
    {
        if (!ensurePlacementConsistency)
        {
            Debug.LogWarning("Placement consistency is disabled. Using random placement.");
            return null;
        }
        
        // 获取Session组件
        Session session = FindObjectOfType<Session>();
        if (session == null)
        {
            Debug.LogError("Session component not found!");
            return null;
        }
        
        // 设置Session的场景名称和角度步长
        session.prefabFolderName = sceneName;
        session.angleStep = angleStep;
        
        // 创建基于场景名称和角度步长的唯一种子
        string placementKey = $"{sceneName}_{angleStep:F1}";
        int sceneSeed = placementKey.GetHashCode();
        
        if (useSeedBasedPlacement)
        {
            // 使用全局种子和场景种子的组合
            int combinedSeed = placementSeed + sceneSeed;
            
            Debug.Log($"Generating consistent placement for {placementKey} with seed {combinedSeed}");
            
            // 使用Session的物体生成方法，但确保一致性
            return GeneratePlacementUsingSession(session, combinedSeed);
        }
        
        return null;
    }
    
    /// <summary>
    /// 使用Session组件生成一致的物体摆放位置
    /// </summary>
    private Dictionary<GameObject, (Vector3 position, Quaternion rotation)> GeneratePlacementUsingSession(Session session, int seed)
    {
        Dictionary<GameObject, (Vector3 position, Quaternion rotation)> placements = new Dictionary<GameObject, (Vector3 position, Quaternion rotation)>();
        
        // 设置Session的固定种子，确保一致性
        session.SetFixedSeed(seed);
        
        // 重新生成物体（这会使用Session.cs中的逻辑）
        session.RegenerateObjects();
        
        // 获取生成的物体
        GameObject[] objects = session.GetObjects();
        if (objects == null || objects.Length == 0)
        {
            Debug.LogWarning("No objects generated by session. Cannot get placements.");
            return placements;
        }
        
        // 记录每个物体的位置和旋转
        foreach (GameObject obj in objects)
        {
            if (obj != null)
            {
                placements[obj] = (obj.transform.position, obj.transform.rotation);
            }
        }
        
        Debug.Log($"Generated {placements.Count} consistent placements using Session logic with seed {seed}");
        return placements;
    }
    
    /// <summary>
    /// 应用一致的物体摆放位置
    /// </summary>
    public void ApplyConsistentPlacement(string sceneName, float angleStep)
    {
        if (!ensurePlacementConsistency)
        {
            Debug.Log("Placement consistency is disabled. Skipping placement application.");
            return;
        }
        
        Dictionary<GameObject, (Vector3 position, Quaternion rotation)> placements = GenerateConsistentPlacement(sceneName, angleStep);
        
        if (placements != null && placements.Count > 0)
        {
            foreach (var kvp in placements)
            {
                GameObject obj = kvp.Key;
                var (position, rotation) = kvp.Value;
                
                if (obj != null)
                {
                    obj.transform.position = position;
                    obj.transform.rotation = rotation;
                    
                    // 更新初始变换记录
                    if (initialTransforms.ContainsKey(obj))
                    {
                        initialTransforms[obj] = (position, rotation);
                    }
                    else
                    {
                        initialTransforms.Add(obj, (position, rotation));
                    }
                }
            }
            
            Debug.Log($"Applied consistent placement for {sceneName} with angleStep {angleStep}");
        }
    }
    
    /// <summary>
    /// 刷新所有物体引用，确保在物体重新生成后引用是最新的
    /// </summary>
    private void RefreshObjectReferences()
    {
        Debug.Log("Refreshing object references...");
        
        // 刷新TrackData组件的物体引用
        if (trackData != null)
        {
            trackData.RefreshObjectReferences();
            Debug.Log("TrackData objects refreshed");
        }
        
        // 更新SimpleTestManager的Objects数组
        Objects = trackData?.Objects;
        Debug.Log($"Updated Objects array: {Objects?.Length ?? 0} objects");
        
        // 清空并重新填充initialTransforms
        initialTransforms.Clear();
        if (Objects != null)
        {
            for (int i = 0; i < Objects.Length; i++)
            {
                if (Objects[i] != null)
                {
                    initialTransforms[Objects[i]] = (Objects[i].transform.position, Objects[i].transform.rotation);
                    Debug.Log($"Object {i}: {Objects[i].name} at {Objects[i].transform.position}");
                }
                else
                {
                    Debug.LogWarning($"Object at index {i} is null after refresh");
                }
            }
        }
        
        Debug.Log("Object references refresh completed");
    }
    
    private void OnTelemetryDataSent(int packetId)
    {
        currentPacketId = packetId;
        Debug.Log($"Received packetId: {packetId}");
    }
    

    private IEnumerator Start()
    {   
        SessionType = SessionTypes[SessionTypeIndex];
        
        PlayerPrefs.SetString("SessionType", SessionType.ToString());
        PlayerPrefs.Save();
        SetConfig();
        
        // 先设置物体，让用户在倒计时期间就能看到
        Objects = trackData?.Objects;
        if (Objects != null)
        {
            foreach (var obj in Objects)
            {
                if (obj == null) continue;
                initialTransforms[obj] = (obj.transform.position, obj.transform.rotation);
            }
        }

        // 使用分组实验系统
        if (useGroupedExperiment && allSessions != null && currentSessionIndex < allSessions.Count)
        {
            ExperimentSession currentSession = allSessions[currentSessionIndex];
            string prefabFolderName = currentSession.sceneName;
            float angleStep = currentSession.angleStep;
            
            Debug.Log($"Starting grouped experiment session: {currentSession}");
            Debug.Log($"Session Index: {currentSessionIndex + 1}/{allSessions.Count}");
            
            // 应用一致的物体摆放位置
            if (ensurePlacementConsistency)
            {
                ApplyConsistentPlacement(prefabFolderName, angleStep);
            }
            
        // 重要：在物体重新生成后，刷新Objects数组引用
        RefreshObjectReferences();
            
        // 生成session name：格式为 {groupName}_{sceneName}_angle{angleStep}
        string sessionName = $"{currentSession.groupName}_{currentSession.sceneName}_angle{currentSession.angleStep:F1}";
        dataRecorder.InitializeExperiment(UserName, SessionType.ToString(), timeLimit, prefabFolderName, sessionName);
        dataRecorder.RecordObjectInitialization(Objects);
        }
        else
        {
            // 原有的实验逻辑
            Session session = FindObjectOfType<Session>();
            string prefabFolderName = session.prefabFolderName;
            float angleStep = session.angleStep;
            
            // 应用一致的物体摆放位置
            if (ensurePlacementConsistency)
            {
                ApplyConsistentPlacement(prefabFolderName, angleStep);
            }
            
            // 生成session name：格式为 {prefabFolderName}_angle{angleStep}
            string sessionName = $"{prefabFolderName}_angle{angleStep:F1}";
            dataRecorder.InitializeExperiment(UserName, SessionType.ToString(), timeLimit, prefabFolderName, sessionName);
            dataRecorder.RecordObjectInitialization(Objects);
        }

        // 清空之前的 trial 数据，开始新的 session
        dataRecorder.ClearTrialData();

        TrialIndex = 0;
        isCountingDown = true; 
        waitingForXButton = true;
        
        // 现在开始倒计时，物体已经显示，但交互被禁用
        yield return StartCoroutine(CountDown());

        InvokeTest();
        
       
    }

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

    private void ReHighlight()
    {        
        if (interactor.LastObject != null)
        {
            Debug.Log("if (interactor.LastObject != null)");
            Renderer currentRenderer = interactor.LastObject.transform.Find("default").GetComponent<MeshRenderer>();
            currentRenderer.sharedMaterial = originalMaterial;
        }

        // 为新的目标物体创建高亮副本
        CreateHighlightCopy(interactor.TargetObject);
        
        Renderer nextRenderer = interactor.TargetObject.transform.Find("default").GetComponent<MeshRenderer>();
        nextRenderer.sharedMaterial = glowMaterial;
    }
    
    private GameObject highlightCopy; // 存储高亮物体的副本
    
    /// <summary>
    /// 为高亮物体创建一个非交互的副本，帮助用户看清物体的形状和姿态
    /// </summary>
    private void CreateHighlightCopy(GameObject targetObject)
    {
        RemoveHighlightCopy();
        if (targetObject == null) return;
        
        // 创建副本
        highlightCopy = Instantiate(targetObject);
        highlightCopy.name = targetObject.name + "_HighlightCopy";
        
        // 设置副本的旋转与原始物体完全一致
        highlightCopy.transform.position = new Vector3(0.0f, -0.40f, 2.0f);
        highlightCopy.transform.rotation = targetObject.transform.rotation;
        highlightCopy.transform.localScale = targetObject.transform.localScale;
        
        // 禁用所有交互组件
        DisableInteractableComponents(highlightCopy);
        
        // 将副本设置为不可见层，避免干扰交互
        highlightCopy.layer = LayerMask.NameToLayer("Ignore Raycast");
        
        Debug.Log($"Created highlight copy for {targetObject.name}");
    }
    
    /// <summary>
    /// 移除高亮物体的副本
    /// </summary>
    private void RemoveHighlightCopy()
    {
         if (highlightCopy != null)
        {
            DestroyImmediate(highlightCopy);
            highlightCopy = null;
            Debug.Log("Removed highlight copy");
        }
    }
    
    /// <summary>
    /// 禁用物体上的所有交互组件
    /// </summary>
    private void DisableInteractableComponents(GameObject obj)
    {
        // 禁用DistanceHandGrabInteractable组件
        var interactable = obj.GetComponentInChildren<DistanceHandGrabInteractable>();
        if (interactable != null)
        {
            interactable.enabled = false;
        }
        
        // 禁用所有Collider组件
        var colliders = obj.GetComponentsInChildren<Collider>();
        foreach (var collider in colliders)
        {
            collider.enabled = false;
        }
        
        // 禁用所有Rigidbody组件
        var rigidbodies = obj.GetComponentsInChildren<Rigidbody>();
        foreach (var rigidbody in rigidbodies)
        {
            rigidbody.isKinematic = true;
            rigidbody.detectCollisions = false;
        }
        
        // 禁用ObjectProperties组件
        var objectProperties = obj.GetComponent<ObjectProperties>();
        if (objectProperties != null)
        {
            objectProperties.enabled = false;
        }
    }
    void Update()
    {   
        if (expandSelectionController != null && IsExpandSession)
        {
            expandSelectionController.ProcessUpdate();
        }
        
        if (isCountingDown)
        {
            CheckXButtonInput();
            return;
        }
        
        if (waitingForSessionTransition)
        {
            // 检查session切换的space键输入
            CheckSessionTransitionInput();
            return;
        }
        
        CreateOrUpdateProgressBar();
        checkGraspingTimeLimit();
    }

    /// <summary>
    /// 检查空格键输入
    /// </summary>
    private void CheckXButtonInput()
    {
        if (waitingForXButton)
        {
            // 检测空格键输入
            if (Input.GetKeyDown(KeyCode.Space))
            {
                waitingForXButton = false;
                Debug.Log("Space key pressed - starting next session");
                
            }
        }
    }
    
    /// <summary>
    /// 检查session切换的空格键输入
    /// </summary>
    private void CheckSessionTransitionInput()
    {
        if (waitingForSessionTransition)
        {
            // 检测空格键输入
            if (Input.GetKeyDown(KeyCode.Space))
            {
                waitingForSessionTransition = false;
                Debug.Log("Space key pressed - transitioning to next session/session type");
                
                // 初始化新session的数据
                InitializeNewSession();
                
                
                // 开始新的session倒计时，并在完成后开始trial
                StartCoroutine(CountDownAndStartTrial());
            }
        }
    }
    
    /// <summary>
    /// 倒计时并开始trial的协程
    /// </summary>
    private IEnumerator CountDownAndStartTrial()
    {
        // 执行倒计时
        yield return StartCoroutine(CountDown());
        
        // 倒计时完成后，开始第一个trial
        InvokeTest();
    }
    
    /// <summary>
    /// 初始化新session的数据
    /// </summary>
    private void InitializeNewSession()
    {
        // 使用分组实验系统
        if (useGroupedExperiment && allSessions != null && currentSessionIndex < allSessions.Count)
        {
            ExperimentSession currentSession = allSessions[currentSessionIndex];
            string prefabFolderName = currentSession.sceneName;
            float angleStep = currentSession.angleStep;
            
            Debug.Log($"Initializing new grouped experiment session: {currentSession}");
            Debug.Log($"Session Index: {currentSessionIndex + 1}/{allSessions.Count}");
            
            // 应用一致的物体摆放位置
            if (ensurePlacementConsistency)
            {
                ApplyConsistentPlacement(prefabFolderName, angleStep);
            }
            
            // 重要：在物体重新生成后，刷新Objects数组引用
            RefreshObjectReferences();
            
            // 生成session name：格式为 {groupName}_{sceneName}_angle{angleStep}
            string sessionName = $"{currentSession.groupName}_{currentSession.sceneName}_angle{currentSession.angleStep:F1}";
            dataRecorder.InitializeExperiment(UserName, SessionType.ToString(), timeLimit, prefabFolderName, sessionName);
            dataRecorder.RecordObjectInitialization(Objects);
        }
        else
        {
            // 原有的实验逻辑
            Session session = FindObjectOfType<Session>();
            string prefabFolderName = session.prefabFolderName;
            float angleStep = session.angleStep;
            
            // 应用一致的物体摆放位置
            if (ensurePlacementConsistency)
            {
                ApplyConsistentPlacement(prefabFolderName, angleStep);
            }
            
            // 生成session name：格式为 {prefabFolderName}_angle{angleStep}
            string sessionName = $"{prefabFolderName}_angle{angleStep:F1}";
            dataRecorder.InitializeExperiment(UserName, SessionType.ToString(), timeLimit, prefabFolderName, sessionName);
            dataRecorder.RecordObjectInitialization(Objects);
        }

        // 清空之前的 trial 数据，开始新的 session
        dataRecorder.ClearTrialData();

        TrialIndex = 0;
        isCountingDown = true; 
        waitingForXButton = true;
    }
    
    /// <summary>
    /// 显示session切换的instructions并等待用户按space键
    /// </summary>
    private void ShowSessionTransitionInstructions()
    {
        if (allSessions == null || currentSessionIndex >= allSessions.Count) return;
        
        string sessionInfo = $"Time out! This session is ended";
        
        CounterText.text = $"{sessionInfo}\nPress Space key to continue";
        CounterText.color = Color.yellow;
        
        // 设置等待状态
        waitingForSessionTransition = true;
        
        Debug.Log($"Showing session transition instructions: {sessionInfo}");
    }
    
    /// <summary>
    /// 显示session type切换的instructions并等待用户按space键
    /// </summary>
    private void ShowSessionTypeTransitionInstructions()
    {
        char nextSessionType = SessionTypes[SessionTypeIndex];
        string method = GetMethodName(nextSessionType);
        
        string sessionTypeInfo = $"Session Type {SessionTypeIndex + 1}/{SessionTypeCount}\nNext Method: {method}\nAll sessions will use this method";
        
        CounterText.text = $"{sessionTypeInfo}\nPress Space key to continue";
        CounterText.color = Color.cyan;
        
        // 设置等待状态
        waitingForSessionTransition = true;
        
        Debug.Log($"Showing session type transition instructions: {sessionTypeInfo}");
    }

    private string GetMethodName(char sessionType)
    {
        switch (sessionType)
        {
            case 'P':
                return "Pure Directional";
            case 'G':
                return "Pure Gesture";
            case 'C':
                return "Combi";
            case 'E':
                return "Expand";
            default:
                return "Unknown";
        }
    }
    

    private void checkGraspingTimeLimit()
    {
        TimeSpan remainingTime = GraspingLimitedTime - DateTime.Now;

        if (remainingTime.TotalSeconds <= 0)
        {
            // Time is up, handle the timeout case here
            // 9: Timeout
            if (currentPacketId > 0)
            {
                // 超时时，设置SelectedObjectName为目标对象名称（因为用户没有选择任何对象）
                SelectedObjectName = TargetObjectName;

                    // 获取最新的分数信息
                Dictionary<string, float> gestureScores = new Dictionary<string, float>();
                Dictionary<string, float> positionScores = new Dictionary<string, float>();
                Dictionary<string, float> finalScores = new Dictionary<string, float>();
                GetLatestScores(gestureScores, positionScores, finalScores);
                dataRecorder.RecordGraspResult(TrialIndex, currentPacketId, SelectedObjectName, "timeout", 
                    (float)(DateTime.Now - GraspingStartTime).TotalSeconds, WrongGraspCount, gestureScores, positionScores, finalScores);
            }
            
            interactor.LastObject = interactor.TargetObject;

            RemoveHighlightCopy();
            
            CompleteCurrentTrial(false);
            
            ReHighlight();
            return;
        }

        // 显示倒计时，格式为 MM:SS
        int minutes = (int)remainingTime.TotalMinutes;
        int seconds = remainingTime.Seconds;
        CounterText.text = $"Time Left: {minutes:D2}:{seconds:D2}";
        CounterText.color = Color.white;
    }

    public void HandleSelectTrue(object sender, EventArgs e)
    {   
        // 获取被选择对象的名称
        if (interactor.SelectedInteractable != null)
        {
            SelectedObjectName = interactor.SelectedInteractable.GetObjName();
        }
        
        // correctGestureFlag: 
        // 1: correct grasp
        if (currentPacketId > 0)
        {
            // 获取最新的分数信息
            Dictionary<string, float> gestureScores = new Dictionary<string, float>();
            Dictionary<string, float> positionScores = new Dictionary<string, float>();
            Dictionary<string, float> finalScores = new Dictionary<string, float>();
            GetLatestScores(gestureScores, positionScores, finalScores);
            dataRecorder.RecordGraspResult(TrialIndex, currentPacketId, SelectedObjectName, "success", 
                (float)(DateTime.Now - GraspingStartTime).TotalSeconds, WrongGraspCount, gestureScores, positionScores, finalScores);
        }

        RemoveHighlightCopy();
        CompleteCurrentTrial(true);
        
    }

    public void HandleSelectFalse(object sender, EventArgs e)
    {   
        // 获取被选择对象的名称
        if (interactor.SelectedInteractable != null)
        {
            SelectedObjectName = interactor.SelectedInteractable.GetObjName();
        }
        
        // correctGestureFlag: 
        // 0: wrong grasp
        if (currentPacketId > 0)
        {
            // 获取最新的分数信息
            Dictionary<string, float> gestureScores = new Dictionary<string, float>();
            Dictionary<string, float> positionScores = new Dictionary<string, float>();
            Dictionary<string, float> finalScores = new Dictionary<string, float>();
            GetLatestScores(gestureScores, positionScores, finalScores);
            dataRecorder.RecordGraspResult(TrialIndex, currentPacketId, SelectedObjectName, "wrong_object", 
                (float)(DateTime.Now - GraspingStartTime).TotalSeconds, WrongGraspCount, gestureScores, positionScores, finalScores);
        }
                
        WrongGraspCount++;

    }

    public void HandleSelectEnd(object sender, EventArgs e)
    {   
        ResetObjects();
        ReHighlight();
    }

    public void HandleSelectInterrupt(object sender, EventArgs e)
    {

    }

    public void RegisterExpandSelection(GameObject selectedObject)
    {
        if (!IsExpandSession)
        {
            Debug.LogWarning("[Expand] RegisterExpandSelection called outside of Expand session.");
            return;
        }

        if (selectedObject == null)
        {
            Debug.LogWarning("[Expand] Selected object is null.");
            return;
        }

        SelectedObjectName = selectedObject.name;
        bool isCorrect = false;
        GameObject currentTarget = GetCurrentTargetObject();
        if (currentTarget != null)
        {
            isCorrect = selectedObject == currentTarget;
        }

        if (currentPacketId > 0)
        {
            Dictionary<string, float> gestureScores = new Dictionary<string, float>();
            Dictionary<string, float> positionScores = new Dictionary<string, float>();
            Dictionary<string, float> finalScores = new Dictionary<string, float>();
            GetLatestScores(gestureScores, positionScores, finalScores);

            string resultLabel = isCorrect ? "success" : "wrong_object";
            dataRecorder.RecordGraspResult(TrialIndex, currentPacketId, SelectedObjectName, resultLabel,
                (float)(DateTime.Now - GraspingStartTime).TotalSeconds, WrongGraspCount, gestureScores, positionScores, finalScores);
        }

        if (isCorrect)
        {
            RemoveHighlightCopy();
            CompleteCurrentTrial(true);
        }
        else
        {
            WrongGraspCount++;
            Debug.LogWarning($"[Expand] Wrong object selected: {SelectedObjectName}. Expected {TargetObjectName}.");
        }

        ResetObjects();
    }

    public void SetConfig()
    {
        ExpConfig config = Session.GetExpConfig(SessionType);
        interactor.MethodID = config.MethodID;
    }
   
    public void InvokeTest()
    {
        UpdateTarget();
        ReHighlight();
    }

    public void UpdateTarget()
    {           
        GameObject currentObject = Objects[TrialIndex];
        if (currentObject == null)
        {
            Debug.LogError($"Object at index {TrialIndex} is null, cannot update target");
            return;
        }
        
        TargetObjectName = currentObject.name;
        WrongGraspCount = 0;
        GraspingStartTime = System.DateTime.Now;
        GraspingLimitedTime = GraspingStartTime.AddSeconds(timeLimit);

        DistanceHandGrabInteractable target = currentObject.GetComponentInChildren<DistanceHandGrabInteractable>();

        target.ObjID = TrialIndex + 1;

        interactor.TargetObject = target.GetGameObject();
        interactor.Target = target;
        interactor.ResetPerformance();

        // 清空之前的进度条，准备记录新的手势数据和分数
        ClearProgressBars();
        
        // 显示实验进度信息
        if (useGroupedExperiment && showExperimentProgress && allSessions != null)
        {
            ExperimentSession currentSession = GetCurrentSession();
            if (currentSession != null)
            {
                string progressInfo = $"Session {currentSessionIndex + 1}/{allSessions.Count}: {currentSession}\nTrial {TrialIndex + 1}/{Objects.Length}";
                Debug.Log($"Experiment Progress: {progressInfo}");
                
                // 更新UI显示（如果有的话）
                if (CounterText != null)
                {
                    CounterText.text = progressInfo;
                }
            }
        }
    }
    
    public GameObject GetCurrentTargetObject()
    {
        if (Objects == null || Objects.Length == 0)
        {
            return null;
        }

        if (TrialIndex < 0 || TrialIndex >= Objects.Length)
        {
            return null;
        }

        return Objects[TrialIndex];
    }
    
    /// <summary>
    /// 清空所有进度条，准备记录新的手势数据和分数
    /// </summary>
    private void ClearProgressBars()
    {
        // 清空final score进度条
        foreach (var progressBar in progressBars)
        {
            if (progressBar != null)
            {
                DestroyImmediate(progressBar.gameObject);
            }
        }
        progressBars.Clear();
        
        // 清空gesture score进度条
        foreach (var gesProgressBar in gesProgressBars)
        {
            if (gesProgressBar != null)
            {
                DestroyImmediate(gesProgressBar.gameObject);
            }
        }
        gesProgressBars.Clear();
        
        // 清空position score进度条
        foreach (var posProgressBar in posProgressBars)
        {
            if (posProgressBar != null)
            {
                DestroyImmediate(posProgressBar.gameObject);
            }
        }
        posProgressBars.Clear();
        
        Debug.Log("Cleared all progress bars for new trial");
    }


    public void CompleteCurrentTrial(bool isSuccessful)
    {

        if (audioSource != null)
        {
            audioSource.Play();
        }

        TrialIndex++;
        // 移除当前的高亮副本
        RemoveHighlightCopy();
        Debug.Log($"Trial completed. TrialIndex: {TrialIndex}, Objects.Length: {Objects.Length}");
        
        if (TrialIndex >= Objects.Length)
        {
            // 当前session的所有trials都完成了
            Debug.Log($"All trials completed for current session. Moving to next session or session type.");
            
            if (useGroupedExperiment && allSessions != null)
            {
                // 完成当前session
                CompleteCurrentSession();
                
                // 尝试移动到下一个session
                if (MoveToNextSession())
                {
                    // 还有更多session，显示instruction并等待用户确认
                    Debug.Log($"Moving to next session: {GetCurrentSession()}");
                    
                    // 保存当前session数据
                    dataRecorder.SaveDataToFiles();

                    // 显示session切换instructions并等待用户按space键
                    ShowSessionTransitionInstructions();
                    return;
                }
                else
                {
                    // 所有session都完成了，移动到下一个session type
                    Debug.Log("All grouped experiment sessions completed for current session type!");
                    
                    // 保存最终数据
                    dataRecorder.SaveDataToFiles();
                    
                    // 移动到下一个session类型
                    SessionTypeIndex++;
                    if (SessionTypeIndex >= SessionTypeCount)
                    {
                        // 所有session type都完成了
                        Debug.Log("All session types completed! Quitting application.");
                        Quit();
                    }
                    else
                    {
                        // 重置session索引，显示session type切换instruction
                        currentSessionIndex = 0;
                        ResetExperimentProgress();
                        Debug.Log($"Moving to next session type: {SessionTypeIndex + 1}/{SessionTypeCount}");
                        
                        // 显示session type切换instructions并等待用户按space键
                        ShowSessionTypeTransitionInstructions();
                        return;
                    }
                }
            }
            else
            {
                // 原有的实验逻辑
                if (SessionTypeIndex >= SessionTypeCount)
                {
                    // If all sessions are finished, quit the application
                    Quit();
                }
                else
                {
                    // 当前session结束，保存数据
                    dataRecorder.SaveDataToFiles();
                    
                    // 数据发送保持启用状态，无需禁用
                    
                    // If all trials are finished, count down and move to the next session
                    StartCoroutine(Start());
                    return;
                }
            }
        }
        else
        {
            // 还有更多trials在当前session中，继续下一个trial
            Debug.Log($"Continuing to next trial: {TrialIndex + 1}/{Objects.Length}");
            
            // 开始下一个trial
            UpdateTarget();
        }
    }

    public void WrongGrasp()
    {
        WrongGraspCount++;
    }

    /// <summary>
    /// 设置所有物体的可见性
    /// </summary>
    /// <param name="visible">true为显示，false为隐藏</param>
    private void SetObjectsVisibility(bool visible)
    {
        if (Objects == null) return;
        
        foreach (var obj in Objects)
        {
            if (obj != null)
            {
                obj.SetActive(visible);
            }
        }
        
        Debug.Log($"Objects visibility set to: {visible}");
    }

    private IEnumerator CountDown()
    {   
        
        
        // 保持interactor启用，但禁用选择功能
        // interactor.enabled = false; // 注释掉这行，保持数据发送
        interactor.useSpaceKeyForSelection = false; // 禁用空格键选择

        // 隐藏所有物体
        SetObjectsVisibility(false);

        // 显示当前session信息和物体预览
        ExperimentSession currentSession = allSessions[currentSessionIndex];
        string method = GetMethodName(SessionType);
        string sessionInfo = $"{currentSessionIndex+1}/{allSessions.Count()}\n Current Session: {currentSession.groupName}_{currentSession.sceneName}_angle{currentSession.angleStep:F1}\nPlease use: {method} method";
        
        // 所有session都等待空格键输入
        CounterText.text = $"{sessionInfo}\nPress Space key to start";
        CounterText.color = Color.yellow; 

        // 等待空格键输入
        while (waitingForXButton)
        {
            yield return null;
        }

        CounterText.text = "Go!";
        CounterText.color = Color.red;
        yield return new WaitForSeconds(1); 

        // 显示所有物体
        SetObjectsVisibility(true);
        
        CounterText.text = "";

        // 重新启用空格键选择功能
        interactor.useSpaceKeyForSelection = true;
        CounterText.color = Color.white;
        isCountingDown = false;
        
        // // 开始第一个trial
        // InvokeTest();
    }

    private void CreateOrUpdateProgressBar()
    {
        if (interactor.candidateScores == null || interactor.candidateScores.Count <= 1)
        {
            Debug.LogWarning($"[SimpleTestManager] No candidate scores available. candidateScores is null: {interactor.candidateScores == null}, count: {interactor.candidateScores?.Count ?? 0}");
            Debug.LogWarning($"[SimpleTestManager] This usually means Python is not sending responses. Check Python server status.");
            return;
        }

        // 解析分数并保存到 UserStudyDataRecorder
        Dictionary<string, float> gestureScores = new Dictionary<string, float>();
        Dictionary<string, float> positionScores = new Dictionary<string, float>();
        Dictionary<string, float> finalScores = new Dictionary<string, float>();
        
        if (!progressBars.Any())
        {   
            // 创建新的进度条
            CreateProgressBars(gestureScores, positionScores, finalScores);
        }
        else 
        {
            // 更新现有进度条
            UpdateProgressBars(gestureScores, positionScores, finalScores);
        }
        
        // 保存分数到 UserStudyDataRecorder
        SaveScoresToRecorder(gestureScores, positionScores, finalScores);
    }

    private void CreateProgressBars(Dictionary<string, float> gestureScores, Dictionary<string, float> positionScores, Dictionary<string, float> finalScores)
    {
        foreach (var scoreEntry in interactor.candidateScores.Skip(1))
        {
            var parts = scoreEntry.Split(new char[] { ' ' }, System.StringSplitOptions.RemoveEmptyEntries);

            if (parts.Length >= 6)  // 现在有6列：PacketID, Name, Gesture, Pos, Weight, Final
            {   
                string name = parts[1];  // 第1列是Name（跳过第0列PacketID）
                float finalScore = float.Parse(parts[5]);  // 第5列是Final
                float gestureScore = float.Parse(parts[2]);  // 第2列是Gesture
                float posScore = float.Parse(parts[3]);  // 第3列是Pos

                // 创建final score进度条
                CreateScoreBar(progressBarPrefab, ScoreText.transform, finalScore, name, new Color32(139, 0, 0, 255), progressBars);
                
                // 创建gesture score进度条
                CreateScoreBar(gesProgressBarPrefab, gesScoreText.transform, gestureScore, name, new Color32(0, 0, 139, 255), gesProgressBars);
                
                // 创建position score进度条
                CreateScoreBar(posProgressBarPrefab, posScoreText.transform, posScore, name, new Color32(0, 139, 0, 255), posProgressBars);
                
                // 保存分数到字典中
                gestureScores[name] = gestureScore;
                positionScores[name] = posScore;
                finalScores[name] = finalScore;
            }
        }
    }

    private void UpdateProgressBars(Dictionary<string, float> gestureScores, Dictionary<string, float> positionScores, Dictionary<string, float> finalScores)
    {
        int index = 0;
        foreach (var scoreEntry in interactor.candidateScores.Skip(1))
        {
            var parts = scoreEntry.Split(new char[] { ' ' }, System.StringSplitOptions.RemoveEmptyEntries);

            if (parts.Length >= 6 && index < progressBars.Count)
            {
                string name = parts[1];  // 第1列是Name（跳过第0列PacketID）
                float finalScore = float.Parse(parts[5]);  // 第5列是Final
                float gestureScore = float.Parse(parts[2]);  // 第2列是Gesture
                float posScore = float.Parse(parts[3]);  // 第3列是Pos

                // 更新final score进度条
                UpdateScoreBar(progressBars[index], finalScore, name);
                
                // 更新gesture score进度条
                UpdateScoreBar(gesProgressBars[index], gestureScore, name);
                
                // 更新position score进度条
                UpdateScoreBar(posProgressBars[index], posScore, name);

                // 保存分数到字典中
                gestureScores[name] = gestureScore;
                positionScores[name] = posScore;
                finalScores[name] = finalScore;

                index++;
            }
        }
    }

    private void CreateScoreBar(GameObject prefab, Transform parent, float score, string name, Color32 color, List<Slider> progressBarList)
    {
        GameObject sliderObject = Instantiate(prefab, parent);
        Slider progressBar = sliderObject.GetComponent<Slider>();

        progressBar.minValue = 0.0f;
        progressBar.maxValue = 1.0f;
        progressBar.value = score;

        GameObject scoreTextObject = new GameObject("ScoreText", typeof(TextMeshProUGUI));
        scoreTextObject.transform.SetParent(sliderObject.transform, false);
        TextMeshProUGUI scoreText = scoreTextObject.GetComponent<TextMeshProUGUI>();
        scoreText.text = $"{name}: {score:F2}";

        scoreText.fontSize = 7;
        scoreText.color = color;
        scoreText.alignment = TextAlignmentOptions.Center;
        RectTransform scoreTextRectTransform = scoreTextObject.GetComponent<RectTransform>();
        scoreTextRectTransform.anchoredPosition = new Vector2(0, 8);
        scoreTextRectTransform.sizeDelta = new Vector2(100, 20);

        progressBarList.Add(progressBar);
    }

    private void UpdateScoreBar(Slider progressBar, float score, string name)
    {
        progressBar.value = score;
        
        Transform scoreTextObject = progressBar.transform.Find("ScoreText");
        if (scoreTextObject != null)
        {
            TextMeshProUGUI scoreText = scoreTextObject.GetComponent<TextMeshProUGUI>();
            scoreText.text = $"{name}: {score:F2}";
        }
    }

    private void SaveScoresToRecorder(Dictionary<string, float> gestureScores, Dictionary<string, float> positionScores, Dictionary<string, float> finalScores)
    {
        if (dataRecorder != null && currentPacketId > 0)
        {
            if (trackData != null && trackData.currentMessage != null)
            {
                dataRecorder.RecordGestureAndScoresToCurrentTrial(TrialIndex, currentPacketId, gestureScores, positionScores, finalScores, trackData.currentMessage);
                Debug.Log($"Saved scores to UserStudyDataRecorder for packetId: {currentPacketId}, trialIndex: {TrialIndex}");
            }
        }
    }
    
    /// <summary>
    /// 获取最新的分数信息
    /// </summary>
    /// <param name="gestureScores">手势分数字典</param>
    /// <param name="positionScores">位置分数字典</param>
    /// <param name="finalScores">最终分数字典</param>
    private void GetLatestScores(Dictionary<string, float> gestureScores, Dictionary<string, float> positionScores, Dictionary<string, float> finalScores)
    {
        if (interactor.candidateScores == null || interactor.candidateScores.Count <= 1)
        {
            Debug.LogWarning($"[GetLatestScores] No candidate scores available. candidateScores is null: {interactor.candidateScores == null}, count: {interactor.candidateScores?.Count ?? 0}");
            return;
        }

        // 解析分数数据，跳过第一行（标题行）
        foreach (var scoreEntry in interactor.candidateScores.Skip(1))
        {
            var parts = scoreEntry.Split(new char[] { ' ' }, System.StringSplitOptions.RemoveEmptyEntries);

            if (parts.Length >= 6)  // 现在有6列：PacketID, Name, Gesture, Pos, Weight, Final
            {   
                string name = parts[1];  // 第1列是Name（跳过第0列PacketID）
                float finalScore = float.Parse(parts[5]);  // 第5列是Final
                float gestureScore = float.Parse(parts[2]);  // 第2列是Gesture
                float posScore = float.Parse(parts[3]);  // 第3列是Pos

                // 保存分数到字典中
                gestureScores[name] = gestureScore;
                positionScores[name] = posScore;
                finalScores[name] = finalScore;
            }
        }
        
        Debug.Log($"GetLatestScores: Retrieved {gestureScores.Count} scores from candidateScores");
    }
    
    private void OnDestroy()
    {
        // 取消订阅事件
        TrackData.OnTelemetryDataSent -= OnTelemetryDataSent;
    }
    
    public void Quit()
    {   
        // 保存实验数据
        if (UserStudyDataRecorder.Instance != null && allSessions.Count > 0)
        {
            UserStudyDataRecorder.Instance.SaveDataToFiles();
        }
        
        #if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
        #else
        Application.Quit();
        #endif
    }

}

