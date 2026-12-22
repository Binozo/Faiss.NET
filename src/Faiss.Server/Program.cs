using System.Text.Json;
using System.Text.Json.Serialization;
using Faiss.Models;
using Faiss.Server;
using Faiss.Server.Endpoints;
using Faiss.Server.Exceptions;
using Faiss.Server.Models;
using Faiss.Server.Services;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddProblemDetails();
builder.Services.AddValidation();

// Add services to the container.
// Learn more about configuring OpenAPI at https://aka.ms/aspnet/openapi
builder.Services.AddOpenApi();

builder.Services.AddSingleton<IndexManager>();

builder.Services.ConfigureHttpJsonOptions(o =>
{
    o.SerializerOptions.PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower;
    o.SerializerOptions.DictionaryKeyPolicy  = JsonNamingPolicy.SnakeCaseLower;
    o.SerializerOptions.Converters.Add(new JsonStringEnumConverter<MetricType>(JsonNamingPolicy.SnakeCaseLower));
    o.SerializerOptions.Converters.Add(new JsonStringEnumConverter<IndexKind>(JsonNamingPolicy.SnakeCaseLower));
    o.SerializerOptions.Converters.Add(new JsonStringEnumConverter<IndexCapabilities>(JsonNamingPolicy.SnakeCaseLower));
    o.SerializerOptions.TypeInfoResolverChain.Insert(0, AppJsonContext.Default);
});

builder.Services.AddExceptionHandler<ClientErrorExceptionHandler>();

var app = builder.Build();

// Configure the HTTP request pipeline.
app.UseExceptionHandler();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.MapIndexEndpoints();

app.Run();