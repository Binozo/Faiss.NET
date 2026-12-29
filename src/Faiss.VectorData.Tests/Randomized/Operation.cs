using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Randomized;

internal abstract record Operation
{
    public abstract Task ApplyAsync(TestCollection collection, Dictionary<int, Entry> model);

    private static Array Vector(TestCollection collection, int seed) => TestVectors.Grid(new Random(seed), collection.Distance, collection.Dimensions);

    public sealed record Upsert(int[] Ids, int Seed) : Operation
    {
        public override async Task ApplyAsync(TestCollection collection, Dictionary<int, Entry> model)
        {
            Entry[] entries = Ids.Select((id, i) => new Entry(id, Tag: (Seed + i) % 4, Vector(collection, Seed + i))).ToArray();
            await collection.UpsertAsync(entries);
            foreach (var entry in entries)
                model[entry.Id] = entry;
        }

        public override string ToString() => $"Upsert(seed {Seed}, ids {string.Join(' ', Ids)})";
    }

    public sealed record Delete(int[] Ids) : Operation
    {
        public override async Task ApplyAsync(TestCollection collection, Dictionary<int, Entry> model)
        {
            await collection.DeleteAsync(Ids);
            foreach (int id in Ids)
                model.Remove(id);
        }

        public override string ToString() => $"Delete({string.Join(' ', Ids)})";
    }

    public sealed record Search(int QuerySeed, int Top, int Skip, int? Tag, int? ThresholdRank) : Operation
    {
        public override async Task ApplyAsync(TestCollection collection, Dictionary<int, Entry> model)
        {
            Array query = Vector(collection, QuerySeed);
            double[] ranked = Oracle.RankedScores(collection.Distance, query, model.Values);
            double? threshold = ThresholdRank is { } rank && ranked.Length > 0 ? ranked[rank % ranked.Length] : null;

            var hits = await collection.SearchAsync(query, Top, Skip, Tag, threshold);
            collection.AssertCorrect(model.Values, hits, IndexCases.IsExact(collection.Kind), query, Top, Skip, Tag, threshold);
        }
    }

    public sealed record Get(int Id) : Operation
    {
        public override async Task ApplyAsync(TestCollection collection, Dictionary<int, Entry> model)
        {
            var actual = await collection.GetAsync(Id);
            var expected = model.GetValueOrDefault(Id);
            Assert.Equal(expected?.Tag, actual?.Tag);
            Assert.Equal(expected?.Vector, actual?.Vector);
        }
    }

    public sealed record GetByTag(int? Tag) : Operation
    {
        public override async Task ApplyAsync(TestCollection collection, Dictionary<int, Entry> model)
            => Assert.Equal(model.Values.Where(entry => Tag is null || entry.Tag == Tag).Select(entry => entry.Id).Order(), (await collection.GetIdsAsync(Tag)).Order());
    }

    public sealed record Recreate : Operation
    {
        public override async Task ApplyAsync(TestCollection collection, Dictionary<int, Entry> model)
        {
            await collection.EnsureDeletedAsync();
            await collection.EnsureExistsAsync();
            model.Clear();
        }
    }

    public static Operation Next(Random random, string kind)
    {
        int Id() => random.Next(60);

        return random.Next(100) switch
        {
            < 25 => new Upsert(Enumerable.Range(0, random.Next(1, 12)).Select(_ => Id()).ToArray(), random.Next(100_000)),
            < 40 => new Delete(Enumerable.Range(0, random.Next(1, 8)).Select(_ => Id()).ToArray()),
            // IVF only becomes interesting after it was trained
            < 45 => new Upsert(Enumerable.Range(random.Next(500), kind == IndexKind.IvfFlat ? 1000 : 100).ToArray(), random.Next(100_000)),
            < 85 => new Search(random.Next(100_000), Top: random.Next(1, 30), Skip: random.Next(3) == 0 ? random.Next(20) : 0, Tag: random.Next(3) == 0 ? random.Next(5) : null, ThresholdRank: random.Next(4) == 0 ? random.Next(1000) : null),
            < 92 => new Get(Id()),
            < 98 => new GetByTag(random.Next(2) == 0 ? random.Next(5) : null),
            _ => new Recreate(),
        };
    }
}
