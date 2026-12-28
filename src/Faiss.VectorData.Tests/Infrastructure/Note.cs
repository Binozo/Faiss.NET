namespace Faiss.VectorData.Tests.Infrastructure;

/// <summary>An ordinary annotated record, as an application would write it.</summary>
public class Note
{
    [VectorStoreKey] public string Id { get; set; } = "";
    [VectorStoreData] public string? Title { get; set; }
    [VectorStoreData] public int Rank { get; set; }
    [VectorStoreData] public string[]? Tags { get; set; }
    [VectorStoreData] public List<string>? Links { get; set; }
    [VectorStoreVector(3, DistanceFunction = DistanceFunction.EuclideanSquaredDistance)] public float[] Vector { get; set; } = [0, 0, 0];

    public static async Task<VectorStoreCollection<string, Note>> CreateCollectionAsync(params Note[] notes)
    {
        var collection = new FaissVectorStore().GetCollection<string, Note>("notes");
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync(notes);
        return collection;
    }
}

/// <summary>A record whose vector is generated from text.</summary>
public class TextNote
{
    [VectorStoreKey] public int Id { get; set; }
    [VectorStoreVector(3, DistanceFunction = DistanceFunction.EuclideanSquaredDistance)] public string? Text { get; set; }
}
